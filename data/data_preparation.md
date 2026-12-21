# Preparing federated datasets

## Dataset sources

1. [PrivPetal benchmark archive](https://drive.google.com/file/d/1YI1aXsdhxPazHvVc8Ighg1jmx5ItpzrA/view?usp=sharing) supplies the encoded California tables and the Instacart tables used in both the 1-FK and 2-FK experiments.
2. [Airbnb New User Bookings](https://www.kaggle.com/competitions/airbnb-recruiting-new-user-bookings/data) supplies the user and session files for Airbnb.

## Data directory layout

The `data/` and `codebase/` folders sit side by side. The tree shows the main inputs and the partitions created after running all preparation variants.

```text
data/
├── data_preparation.md
├── California/
│   ├── household.csv
│   ├── household_domain.json
│   ├── individual.csv
│   └── individual_domain.json
├── California-Federated/
│   ├── K=2/
│   ├── K=5/
│   │   ├── schema.json
│   │   ├── clients.json
│   │   ├── preparation_report.json
│   │   ├── client-01_parent.csv
│   │   ├── client-01_child.csv
│   │   ├── ...                    # remaining client pairs
│   │   ├── holdout_parent.csv
│   │   └── holdout_child.csv
│   ├── K=10/
│   ├── Skewed/
│   └── Attribute-Biased/
├── instacart-one-fk-source/
│   ├── orders.csv
│   ├── order_products.csv
│   └── schema.json
├── Instacart-1FK/
│   └── K=5/
├── instacart/
│   ├── users.csv
│   ├── orders.csv
│   ├── order_products.csv
│   └── *_domain.json              # one per table
├── input_data/
│   └── instacart/
│       └── orders.csv             # order history for 2-FK
├── Instacart-2FK/
│   ├── schema.json
│   ├── clients.json
│   ├── preparation_report.json
│   ├── client-000/
│   │   ├── users.csv
│   │   ├── orders.csv
│   │   └── order_products.csv
│   ├── ...                        # remaining clients
│   ├── edge-0/
│   └── edge-1/
├── AirBnB/
│   ├── raw/original/
│   └── preprocess.py
├── AirBnB-C/
│   ├── user.csv
│   ├── session.csv
│   └── schema.json
└── AirBnB-C-Federated/
    └── K=3/
```

The other 1-FK partitions follow the California `K=5/` example. Holdout files appear only when the configuration reserves a test set.

## Shared preparation steps

- Run all commands from **`published-code/codebase/`**. The [README](../README.md) covers environment setup and a California experiment.
- Keep source tables and prepared partitions in the sibling `../data/` folder. Paths in [1-FK configs](../codebase/src/configs/) resolve from `codebase/src/configs/`, so `../../../data/` there refers to the same folder.
- Choose a fresh output directory for each partition. After preparation, check `preparation_report.json` for row counts and `clients.json` for file assignments. Use the same prepared partition for all methods in a comparison.
- To submit a preparation script through Slurm, create `logs/` with `mkdir -p logs` and run `sbatch scripts/<script-name>.sh` from `codebase/`. The direct commands below run the same Python modules.

## California [1]

- From the PrivPetal archive, extract `household.csv`, `individual.csv`, `household_domain.json` and `individual_domain.json` into `../data/California/`. The tables join on `HOUSEHOLD`.
- The [supplied California config](../codebase/src/configs/california-full-prepare.json) selects all 616,115 households and reserves 20% for testing before assigning clients. Keep the seed and holdout fixed across partitions. Each individual follows their household.
- **The supplied config generates the attribute-biased partition.** The default synthesis configs read the uniform `K=5` partition. To prepare that input, save the following as `src/configs/california-uniform-prepare.json`.

  ```json
  {
    "public_benchmark": true,
    "input_directory": "../../../data/California",
    "output_directory": "../../../data/California-Federated/K=5",
    "parent_rows": null,
    "clients": 5,
    "holdout_fraction": 0.2,
    "seed": 20260819,
    "child_chunk_rows": 262144
  }
  ```

- Run `PYTHONPATH=src python3 -m main.implementation.prepare --config src/configs/california-uniform-prepare.json`.

### Different client counts (K)

- Use the uniform example for **2**, **5** and **10** clients. For each run, set `clients` and the matching `K=2`, `K=5` or `K=10` suffix in `output_directory`, then run the command above. Reuse any partition already prepared.
- Set each synthesis config’s `input.data_dir` to the chosen partition and update its output path for the run and K. The K sweep uses the original method’s K=5 release as the common baseline.

### Different client distributions (K=5)

- **Uniform** is the default when both distribution options are omitted.
- **Skewed** — save this example as `src/configs/california-skewed-prepare.json`. The client shares are 5%, 10%, 20%, 25% and 40%.

  ```json
  {
    "public_benchmark": true,
    "input_directory": "../../../data/California",
    "output_directory": "../../../data/California-Federated/Skewed",
    "parent_rows": null,
    "clients": 5,
    "holdout_fraction": 0.2,
    "client_percentages": [5, 10, 20, 25, 40],
    "seed": 20260819,
    "child_chunk_rows": 262144
  }
  ```

  Run `PYTHONPATH=src python3 -m main.implementation.prepare --config src/configs/california-skewed-prepare.json`.

- **Attribute-biased** — the supplied config assigns each household to its PUMA’s preferred client with probability 0.8. Otherwise it chooses a client at random. These fields control the variant in `california-full-prepare.json`.

  ```json
  {
    "output_directory": "../../../data/California-Federated/Attribute-Biased",
    "partition_bias": {
      "attribute": "parent.PUMA",
      "strength": 0.8
    }
  }
  ```

  Run `PYTHONPATH=src python3 -m main.implementation.prepare --config src/configs/california-full-prepare.json` or submit `sbatch scripts/generate_california.sh`.

## Instacart [1]

- Both experiments use subsets of PrivPetal’s encoded Instacart dataset [1].
  - **1-FK** uses the supplied order-level view in `../data/instacart-one-fk-source/`. It requires `orders.csv`, `order_products.csv` and `schema.json`.
  - **2-FK** uses `../data/instacart/`. Extract `users.csv`, `orders.csv`, `order_products.csv` and the corresponding three `*_domain.json` files from the archive.
  - **Minimum files under `../data/input_data/`** — only 2-FK needs `instacart/orders.csv`. Its `order_id`, `user_id` and `order_number` columns establish order chronology.

### 1-FK — orders → order products [1]

- If the order-level view is missing, run `unzip ../data/instacart-one-fk-source.zip -d ../data`. This view retains orders with observed prior baskets and removes `user_id`.
- Run `PYTHONPATH=src python3 -m main.implementation.prepare --config src/configs/instacart-1fk-prepare.json` or submit `sbatch scripts/generate_instacart_1fk.sh`.
- The [1-FK config](../codebase/src/configs/instacart-1fk-prepare.json) samples 312,500 orders and reserves 62,500 for testing. It distributes the remaining **250,000 orders** and their items equally across five clients in `../data/Instacart-1FK/K=5/`.

### 2-FK — users → orders → order products [1]

- Submit `sbatch scripts/generate_instacart_2fk.sh` or run the equivalent command below.

  ```bash
  PYTHONPATH=src python3 -m multi_fk_synthesis prepare ../data/instacart ../data/Instacart-2FK \
    --users 25000 --clients 5 --orders-cap 3 --items-cap 13 --seed 42 \
    --order-history ../data/input_data/instacart/orders.csv
  ```

- The [2-FK launcher](../codebase/scripts/generate_instacart_2fk.sh) selects **25,000 users**, keeps up to the latest three observed prior orders per user and 13 items per order, and assigns each user’s complete group to one of five clients.

## Airbnb [2]

- Use the supplied `../data/AirBnB-C/` tables or rebuild them from the competition files [2]. Place `train_users_2.csv`, `test_users.csv` and `sessions.csv.zip` in `../data/AirBnB/raw/original/`. The [manifest](AirBnB/raw/original/manifest.json) lists the exact downloads and SHA-256 hashes checked by the script.
- To rebuild, run `python3 ../data/AirBnB/preprocess.py`. It encodes training users and sessions, samples the endpoint groups and caps sessions at 20 per user.
- To create the experiment cohort in a fresh `../data/AirBnB-C/` directory, keep only users with sessions. This preserves the original IDs and row order.

  ```bash
  python3 - <<'PY'
  from pathlib import Path
  from shutil import copyfile
  import pandas as pd

  source, target = Path("../data/AirBnB"), Path("../data/AirBnB-C")
  users = pd.read_csv(source / "user.csv")
  sessions = pd.read_csv(source / "session.csv", usecols=["user_id"])
  users = users[users.user_id.isin(sessions.user_id)]
  assert (len(users), len(sessions)) == (26325, 255003)
  target.mkdir()
  users.to_csv(target / "user.csv", index=False)
  for name in ("schema.json", "session.csv"):
      copyfile(source / name, target / name)
  PY
  ```

- Run `PYTHONPATH=src python3 -m main.implementation.prepare --config src/configs/airbnb-prepare.json` or submit `sbatch scripts/generate_airbnb.sh`. The [Airbnb config](../codebase/src/configs/airbnb-prepare.json) distributes all **26,325 users** and **255,003 sessions** across three clients in `../data/AirBnB-C-Federated/K=3/`.
