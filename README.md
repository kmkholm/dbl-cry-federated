# HopeCryNet and SurProtoFed

Code for classifying the five Dunstan Baby Language (DBL) pre-cry categories with HopeCryNet, and for
training it with the SurProtoFed federated procedure, under splits grouped by recording identifier.

## Data

Two public corpora are expected under `--data_root`, each with one folder per class
(`eairh`, `eh`, `heh`, `neh`, `owh`): `dunstan  337` (DS1, 337 clips) and `1214 Collected Data` (DS2, 1,214 clips).

## Usage

```
pip install -r requirements.txt
python pipeline.py --data_root data --out out --phase features
python pipeline.py --data_root data --out out --phase run --shard 0/3   # also 1/3 and 2/3
python pipeline.py --data_root data --out out --phase report
```

`--phase list` prints the job list and `--phase smoke` runs a short check. Every job writes
`out/jobs/<job_id>.json` and is skipped when that file exists, so an interrupted shard can be restarted.

## Protocol

- Splits are grouped by recording identifier (70/10/20, stratified by class); no identifier appears in two partitions.
- The validation set is the only data used for early stopping, checkpoint choice, federated round choice and the MFO fitness.
- The test set of each split is scored once.
- Federated clients receive whole recording identifiers; only parameters, control variates, mean surprise and
  class-level sums and counts of embeddings leave a client.

## Licence

MIT. Dr. Mohammed Tawfik (ORCID 0000-0002-1227-387X).
