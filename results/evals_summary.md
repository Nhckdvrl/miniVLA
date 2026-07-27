# 评测结果汇总

| policy | suite | success% | n_eps | 分片 | 耗时(s) |
|---|---|---|---|---|---|
| p3_expert_nas1 | libero_10 | 32.0 | 100 | 2 | 3971 |
| p3_expert_nas1 | libero_goal | 78.0 | 100 | 2 | 2442 |
| p3_expert_nas1 | libero_object | 74.0 | 100 | 2 | 2776 |
| p3_expert_nas1 | libero_spatial | 66.0 | 100 | 2 | 2972 |
| ref_smolvla_libero | libero_10 | 38.0 | 100 | 1 | 4408 |
| ref_smolvla_libero | libero_goal | 67.0 | 100 | 1 | 2879 |
| ref_smolvla_libero | libero_object | 78.0 | 100 | 1 | 3000 |
| ref_smolvla_libero | libero_spatial | 68.0 | 100 | 1 | 3186 |

## 主表 (成功率 %)

| policy | libero_spatial | libero_object | libero_goal | libero_10 | 平均 |
|---|---|---|---|---|---|
| p3_expert_nas1 | 66.0 | 74.0 | 78.0 | 32.0 | **62.50** |
| ref_smolvla_libero | 68.0 | 78.0 | 67.0 | 38.0 | **62.75** |
