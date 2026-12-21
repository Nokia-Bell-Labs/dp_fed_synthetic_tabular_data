"""Optional attribute-biased allocation of whole training parent groups."""

import numpy as np

from .config import fields, number


def biased_partitions(parent, selected, clients, probabilities, schema, settings, seed):
    """Assign by attribute preference without enforcing client-size quotas.

    Each observed value chooses a preferred client. Each household follows that
    preference with probability strength, otherwise choosing a client independently.
    """
    fields(settings, ("attribute", "strength"), "partition_bias")
    attribute = settings["attribute"]
    if not isinstance(attribute, str) or not attribute.startswith("parent."):
        raise ValueError("partition_bias.attribute must name a modeled parent.<attribute>")
    column = attribute[len("parent."):]
    if column not in schema["parent"]["attributes"]:
        raise ValueError("partition_bias.attribute must name a modeled parent.<attribute>")
    strength = number(settings["strength"], "partition_bias.strength", strict=False)
    if strength > 1:
        raise ValueError("partition_bias.strength must be between 0 and 1")
    values = parent.iloc[selected][column]
    if values.isna().any():
        raise ValueError("partition_bias attribute must be nonmissing for training parents")
    rng = np.random.default_rng(seed)
    # Factorize sorted values so preferences do not depend on input row order.
    unique, codes = np.unique(values.to_numpy(), return_inverse=True)
    preferred = rng.choice(clients, size=len(unique), p=probabilities)
    owners = rng.choice(clients, size=len(selected), p=probabilities)
    follow = rng.random(len(selected)) < strength
    owners[follow] = preferred[codes[follow]]
    partitions = [selected[owners == client] for client in range(clients)]
    summary = {
        "mode": "attribute_biased", "attribute": attribute, "strength": strength,
        "algorithm": "attribute_preferred_client_v1",
        "client_attribute_counts": [
            {str(value): int(count) for value, count in parent.iloc[indices][column].value_counts().items()}
            for indices in partitions
        ],
    }
    return partitions, summary