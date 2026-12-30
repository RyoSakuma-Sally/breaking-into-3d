# Breaking into 3D

Evaluation data and code for the paper

> **Breaking into 3D: Upside-Down Augmentation Cuts Monocular Lifting Error on Breakdance Inversions by About 30 Percent**
>
> Ryo Sakuma and Shinnosuke Ishikawa (Graduate School of Artificial Intelligence and Science, Rikkyo University, Tokyo, Japan)
>
> Accepted to VISAPP 2027 (short paper). [arXiv:2612.45724](https://arxiv.org/abs/2612.45724)

## Data

Data files: [Hugging Face](https://huggingface.co/datasets/breaking-into-3d/breaking-into-3d)

Evaluation data of real breaking inversions captured with three synchronized smartphones
(two dancers, 40 takes, 2,688 inverted instants or about 108 s), and the evaluation protocol of the paper:

| Item | Description |
|---|---|
| Reference 3D | Joint positions triangulated from three smartphones (GT-3) and from the two cameras other than the input camera (GT-2) |
| Detected 2D | Detected 2D joints, used as input to the lifter |
| Camera parameters | Calibration of the three cameras for each capture segment |
| Evaluation code | `evaluate.py`: builds the lifter inputs and scores predictions with the protocol of the paper |
| Protocol | Capture and calibration procedure (`PROTOCOL.md`) |

**Not released:** face-revealing video. The data therefore support evaluating lifting from detected 2D, but not re-evaluating 2D detectors.

## Evaluation

`evaluate.py` needs only NumPy.

```bash
# 1) 81-frame inputs for your lifter (H36M-17 joints, 2D normalized, confidence channel = 1)
python evaluate.py export --data data/windows/gt3_windows.npz --out gt3_inputs.npz
# 2) run your lifter on X and save predictions as key 'pred', shape (N, 81, 17, 3), same order as X
# 3) score: error in body units and front/back accuracy, for inverted and non-inverted frames
python evaluate.py score --data data/windows/gt3_windows.npz --pred my_predictions.npz
```

Notes on reproducing the paper:
- Unusable input frames are interpolated within the whole 243-frame segment (the proceedings version says "within the 81-frame window"; corrected in the arXiv version); the reported numbers are computed this way.
- Table 1 of the paper was rounded in two steps (to 4 decimals, then to 3), so `evaluate.py` can differ in the last digit for three cells.
- We checked that `evaluate.py` reproduces every inverted-frame value of Table 1 from the stored predictions of the paper's models.

## License

Data and code: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial research).

## Ethics

Both dancers gave informed consent. The use of the data was reviewed and approved by the ethics committee of the Graduate School of Artificial Intelligence and Science, Rikkyo University (approval RAIER-2610-001, 23 October 2026), and both dancers gave written consent to the release of their joint data. The dancers' names are not disclosed.

## Citation

```bibtex
@inproceedings{sakuma2027breaking,
  title     = {Breaking into 3D: Upside-Down Augmentation Cuts Monocular Lifting Error on Breakdance Inversions by About 30 Percent},
  author    = {Sakuma, Ryo and Ishikawa, Shinnosuke},
  booktitle = {Proceedings of the 22nd International Conference on Computer Vision Theory and Applications (VISAPP 2027)},
  publisher = {SCITEPRESS},
  year      = {2027},
  note      = {arXiv:2612.45724}
}
```

Pages and DOI will be added when the proceedings are published.
