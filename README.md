# MAPointerNet

This is the implementation of our work, *Learning to Shorten the Longest Route: Idle-Aware Parallel Route Construction for the Min-Max Multiple Traveling Salesman Problem* (AAAI 2027)

## environment

```bash
pip install -r requirements.txt
```

## data and checkpoint

- `data/mtsp`
- `data/tsplib`

- `checkpoints/mtsp50/MAPointerNet_100.pth`
- `checkpoints/mtsp100/MAPointerNet_100.pth`

## train

```bash
python trainers/trainer.py
```

## eval

```bash
python evaluators/eval_mtsp_from_file.py --eval_dataset_path data/mtsp/mtsp100_test_seed3333.pkl --model_dir checkpoints/mtsp100 --model_name MAPointerNet --agent_id 100 --agent_num  10
```

