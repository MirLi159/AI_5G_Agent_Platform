# Model B2 SHIELD label provenance audit

- Dataset root: `D:\Codex\work\5g_real_data_audit\extracted\shield\SHIELD_Dataset_v1`
- Inspected files: 3
- Ground-truth candidate found: False

## Conclusion

No row/window ground-truth label column or attack schedule was found in the locally released SHIELD dataset. The official LSTM output cannot be used as its own label, so F1 remains scientifically unavailable.

## Metric boundary

The pretrained LSTM prediction is not a ground-truth label. F1/ROC-AUC will only be produced after an independently recorded attack schedule or labels are aligned by complete experiment session.
