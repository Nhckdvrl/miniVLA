# 评测结果汇总

| policy | suite | success% | n_eps | 分片 | 耗时(s) |
|---|---|---|---|---|---|
| p3_expert_nas1 | libero_10 | 32.0 | 100 | 2 | 3971 |
| p3_expert_nas1 | libero_goal | 78.0 | 100 | 2 | 2442 |
| p3_expert_nas1 | libero_object | 74.0 | 100 | 2 | 2776 |
| p3_expert_nas1 | libero_spatial | 66.0 | 100 | 2 | 2972 |
| p3_expert_nas10 | libero_10 | 54.0 | 100 | 2 | 2062 |
| p3_expert_nas10 | libero_goal | 86.0 | 100 | 2 | 1787 |
| p3_expert_nas10 | libero_object | 88.0 | 100 | 2 | 1686 |
| p3_expert_nas10 | libero_spatial | 71.0 | 100 | 2 | 1924 |
| p3_expert_nas25 | libero_10 | 50.0 | 100 | 2 | 1971 |
| p3_expert_nas25 | libero_goal | 79.0 | 100 | 2 | 1687 |
| p3_expert_nas25 | libero_object | 80.0 | 100 | 2 | 1636 |
| p3_expert_nas25 | libero_spatial | 72.0 | 100 | 2 | 1840 |
| p3_expert_nas5 | libero_10 | 49.0 | 100 | 2 | 2122 |
| p3_expert_nas5 | libero_goal | 80.0 | 100 | 2 | 1752 |
| p3_expert_nas5 | libero_object | 88.0 | 100 | 2 | 1837 |
| p3_expert_nas5 | libero_spatial | 70.0 | 100 | 2 | 2006 |
| p3_expert_nas50 | libero_10 | 29.0 | 100 | 2 | 1888 |
| p3_expert_nas50 | libero_goal | 67.0 | 100 | 2 | 1646 |
| p3_expert_nas50 | libero_object | 66.0 | 100 | 2 | 1616 |
| p3_expert_nas50 | libero_spatial | 43.0 | 100 | 2 | 1721 |
| p3b_ftbase_nas1 | libero_10 | 26.0 | 100 | 2 | 4050 |
| p3b_ftbase_nas1 | libero_goal | 49.0 | 100 | 2 | 2807 |
| p3b_ftbase_nas1 | libero_object | 60.0 | 100 | 2 | 2787 |
| p3b_ftbase_nas1 | libero_spatial | 63.0 | 100 | 2 | 3046 |
| p3b_ftbase_nas10 | libero_10 | 53.0 | 100 | 2 | 2262 |
| p3b_ftbase_nas10 | libero_goal | 83.0 | 100 | 2 | 2044 |
| p3b_ftbase_nas10 | libero_object | 88.0 | 100 | 2 | 1932 |
| p3b_ftbase_nas10 | libero_spatial | 69.0 | 100 | 2 | 2084 |
| p5_lora_nas1 | libero_10 | 3.0 | 100 | 2 | 4393 |
| p5_lora_nas1 | libero_goal | 28.0 | 100 | 2 | 3137 |
| p5_lora_nas1 | libero_object | 19.0 | 100 | 2 | 2969 |
| p5_lora_nas1 | libero_spatial | 18.0 | 100 | 2 | 3144 |
| p5_lora_nas10 | libero_10 | 5.0 | 100 | 2 | 2012 |
| p5_lora_nas10 | libero_goal | 31.0 | 100 | 2 | 1758 |
| p5_lora_nas10 | libero_object | 37.0 | 100 | 2 | 1686 |
| p5_lora_nas10 | libero_spatial | 9.0 | 100 | 2 | 1668 |
| p6_wm_nas1 | libero_10 | 38.0 | 100 | 2 | 4026 |
| p6_wm_nas1 | libero_goal | 79.0 | 100 | 2 | 2868 |
| p6_wm_nas1 | libero_object | 65.0 | 100 | 2 | 2802 |
| p6_wm_nas1 | libero_spatial | 71.0 | 100 | 2 | 2986 |
| p6_wm_nas10 | libero_10 | 50.0 | 100 | 2 | 1964 |
| p6_wm_nas10 | libero_goal | 85.0 | 100 | 2 | 1645 |
| p6_wm_nas10 | libero_object | 83.0 | 100 | 2 | 1633 |
| p6_wm_nas10 | libero_spatial | 72.0 | 100 | 2 | 1816 |
| ref_smolvla_libero | libero_10 | 38.0 | 100 | 1 | 4408 |
| ref_smolvla_libero | libero_goal | 67.0 | 100 | 1 | 2879 |
| ref_smolvla_libero | libero_object | 78.0 | 100 | 1 | 3000 |
| ref_smolvla_libero | libero_spatial | 68.0 | 100 | 1 | 3186 |

## 主表 (成功率 %)

| policy | libero_spatial | libero_object | libero_goal | libero_10 | 平均 |
|---|---|---|---|---|---|
| p3_expert_nas1 | 66.0 | 74.0 | 78.0 | 32.0 | **62.50** |
| p3_expert_nas10 | 71.0 | 88.0 | 86.0 | 54.0 | **74.75** |
| p3_expert_nas25 | 72.0 | 80.0 | 79.0 | 50.0 | **70.25** |
| p3_expert_nas5 | 70.0 | 88.0 | 80.0 | 49.0 | **71.75** |
| p3_expert_nas50 | 43.0 | 66.0 | 67.0 | 29.0 | **51.25** |
| p3b_ftbase_nas1 | 63.0 | 60.0 | 49.0 | 26.0 | **49.50** |
| p3b_ftbase_nas10 | 69.0 | 88.0 | 83.0 | 53.0 | **73.25** |
| p5_lora_nas1 | 18.0 | 19.0 | 28.0 | 3.0 | **17.00** |
| p5_lora_nas10 | 9.0 | 37.0 | 31.0 | 5.0 | **20.50** |
| p6_wm_nas1 | 71.0 | 65.0 | 79.0 | 38.0 | **63.25** |
| p6_wm_nas10 | 72.0 | 83.0 | 85.0 | 50.0 | **72.50** |
| ref_smolvla_libero | 68.0 | 78.0 | 67.0 | 38.0 | **62.75** |
