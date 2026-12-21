"""Persistent spawn workers with strict ownership and no automatic retries."""

from __future__ import annotations

import multiprocessing as mp
import os
import resource
import time

from threadpoolctl import threadpool_limits

from main.common_utils.mrf import ExactMRF
from .measurement import ClientMeasurements


def _rss_bytes():
    import sys
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _client_worker(connection, assignments, schema, mechanism, execution, mu_cap, stages, row_bounds, family_limits,
                   central_dp=False, non_dp=False, root_sensitivity=1.0):
    try:
        with threadpool_limits(limits=execution["cpu_threads_per_process"]):
            clients = {client_id: ClientMeasurements(client_id, files, schema, mechanism,
                                                      execution["npm_chunk_tuples"], mu_cap, stages, row_bounds, family_limits,
                                                      central_dp=central_dp, non_dp=non_dp, root_sensitivity=root_sensitivity)
                       for client_id, files in assignments}
            connection.send(("ready", None))
            while True:
                operation, value = connection.recv()
                if operation == "close":
                    break
                if operation == "release":
                    descriptor = value
                    responses = {client_id: client.release(descriptor) for client_id, client in sorted(clients.items())}
                    connection.send(("result", responses))
                    del responses
                elif operation == "ledger":
                    if central_dp or non_dp:
                        raise PermissionError("exact client messages have no local DP ledger")
                    connection.send(("result", {client_id: client.ledger.report(value)
                                                for client_id, client in sorted(clients.items())}))
                elif operation == "resources":
                    connection.send(("result", {"pid": os.getpid(), "peak_rss_bytes": _rss_bytes()}))
                else:
                    raise ValueError("unknown client operation")
    except BaseException:
        # Private row values, identifiers, exact counts, and local validation
        # details must never be sent to the coordinator, including in errors.
        try:
            connection.send(("failed", "client worker failed; run aborted without retry"))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        connection.close()


def _mrf_worker(connection, device, gpu_id, threads):
    models = {}
    try:
        with threadpool_limits(limits=threads):
            if device == "cuda":
                import cupy
                cupy.cuda.Device(gpu_id).use()
            connection.send(("ready", None))
            while True:
                operation, job_id, value = connection.recv()
                if operation == "close":
                    break
                if operation == "create":
                    if job_id in models:
                        raise ValueError("model job already exists")
                    models[job_id] = ExactMRF(device=device, gpu_id=gpu_id, **value)
                    result = models[job_id].plan
                elif operation == "add":
                    result = models[job_id].add_constraint(**value)
                elif operation == "fit":
                    result = models[job_id].fit(**value)
                elif operation == "marginals":
                    model = models[job_id]
                    result = {scope: model.to_numpy(model.marginal(scope)) for scope in value}
                elif operation == "sample":
                    import numpy as np
                    result = models[job_id].sample(value["count"], np.random.default_rng(value["seed"]))
                elif operation == "substitute":
                    import numpy as np
                    diagnostics = {}
                    samples = models[job_id].sample_target(value["target"], value["evidence"],
                        np.random.default_rng(value["seed"]), value["chunk_rows"], diagnostics=diagnostics)
                    result = {"samples": samples, "diagnostics": diagnostics}
                elif operation == "drop":
                    del models[job_id]
                    if device == "cuda":
                        cupy.get_default_memory_pool().free_all_blocks()
                    result = None
                elif operation == "resources":
                    result = {"pid": os.getpid(), "peak_rss_bytes": _rss_bytes(), "device": device, "gpu_id": gpu_id}
                    if device == "cuda":
                        result["gpu_pool_allocated_bytes"] = cupy.get_default_memory_pool().total_bytes()
                        result["gpu_pool_used_bytes"] = cupy.get_default_memory_pool().used_bytes()
                else:
                    raise ValueError("unknown MRF operation")
                connection.send(("result", result))
    except BaseException as error:
        try:
            connection.send(("failed", f"MRF worker failed: {type(error).__name__}: {error}"))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        connection.close()


def _receive(connection, process):
    while not connection.poll(0.1):
        if not process.is_alive():
            raise RuntimeError("worker exited before responding; no retry is permitted")
    try:
        status, payload = connection.recv()
    except EOFError as error:
        raise RuntimeError("worker connection closed; run aborted") from error
    if status not in ("ready", "result"):
        raise RuntimeError(payload)
    return payload


class ClientPool:
    def __init__(self, clients, schema, config, mu_cap, stages, family_limits=None, *, root_sensitivity=1.0):
        execution = config.values["execution"]
        self.permutation_order = min(config.values["mechanism"]["permutation_order"],
                                     config.values["mechanism"]["max_group_size"])
        if config.values["method"] == "pooled":
            assignments = [("pooled", tuple(clients))]
        else:
            assignments = [(client.client_id, (client,)) for client in clients]
        self.client_ids = tuple(sorted(item[0] for item in assignments))
        self.workers = []
        context = mp.get_context("spawn")
        count = execution["client_processes"]
        try:
            for index in range(count):
                parent, child = context.Pipe()
                assigned = assignments[index::count]
                process = context.Process(target=_client_worker,
                                          args=(child, assigned, schema, config.values["mechanism"],
                                                execution, mu_cap, stages,
                                                config.values["resources"].get("client_row_bounds"), family_limits,
                                                config.values["method"] == "federated_central_dp",
                                                config.values["method"] == "federated_non_dp", root_sensitivity))
                process.start()
                child.close()
                self.workers.append((parent, process))
            for connection, process in self.workers:
                _receive(connection, process)
        except BaseException:
            self.close()
            raise

    def _broadcast(self, operation, value):
        for connection, _ in self.workers:
            connection.send((operation, value))
        return [_receive(connection, process) for connection, process in self.workers]

    def release(self, descriptor):
        if descriptor.clients != self.client_ids:
            raise ValueError("descriptor participant set differs from the client pool")
        results = {}
        for response in self._broadcast("release", descriptor):
            results.update(response)
        if tuple(sorted(results)) != self.client_ids:
            raise RuntimeError("client dropout; run aborted")
        return results

    def ledgers(self, delta):
        results = {}
        for response in self._broadcast("ledger", delta):
            results.update(response)
        return results

    def resources(self):
        return self._broadcast("resources", None)

    def close(self):
        for connection, process in self.workers:
            try:
                connection.send(("close", None))
            except (BrokenPipeError, EOFError, OSError):
                pass
            process.join(timeout=1)
            if process.is_alive():
                process.terminate()
                process.join()
            connection.close()


class MRFPool:
    def __init__(self, execution):
        self.workers = []
        self.jobs = {}
        self.pending = set()
        context = mp.get_context("spawn")
        try:
            for index in range(execution["mrf_processes"]):
                gpu = (execution["gpu_ids"][index % len(execution["gpu_ids"])]
                       if execution["device"] == "cuda" else None)
                parent, child = context.Pipe()
                process = context.Process(target=_mrf_worker,
                                          args=(child, execution["device"], gpu, execution["cpu_threads_per_process"]))
                process.start()
                child.close()
                self.workers.append((parent, process))
            for connection, process in self.workers:
                _receive(connection, process)
        except BaseException:
            self.close()
            raise

    def assign(self, job_id, logical_index):
        self.jobs[job_id] = logical_index % len(self.workers)

    def submit(self, operation, job_id, value=None):
        index = self.jobs[job_id]
        if index in self.pending:
            raise RuntimeError("one outstanding command per MRF worker is permitted")
        self.workers[index][0].send((operation, job_id, value))
        self.pending.add(index)

    def receive(self, job_id):
        index = self.jobs[job_id]
        result = _receive(*self.workers[index])
        self.pending.remove(index)
        return result

    def call(self, operation, job_id, value=None):
        self.submit(operation, job_id, value)
        return self.receive(job_id)

    def resources(self):
        if self.pending:
            raise RuntimeError("resource reports require completed outstanding commands")
        for connection, _ in self.workers:
            connection.send(("resources", "", None))
        return [_receive(connection, process) for connection, process in self.workers]

    def close(self):
        for connection, process in self.workers:
            try:
                connection.send(("close", "", None))
            except (BrokenPipeError, EOFError, OSError):
                pass
            process.join(timeout=1)
            if process.is_alive():
                process.terminate()
                process.join()
            connection.close()