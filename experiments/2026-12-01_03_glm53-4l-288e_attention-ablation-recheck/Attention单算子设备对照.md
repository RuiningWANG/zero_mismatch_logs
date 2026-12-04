# Attention 单算子设备时间

两个采样版本分别是新基线和只加入 Attention 整组改动的版本。训练采一轮更新的四个 rank，推理只采一套引擎 TP rank 0 的 prefill、decode。未开 profiler 的整步结果见 [Attention 逐改动性能结论](Attention逐改动性能复测.md)。

## train

原生及 Attention 版各取得 4 和 4 份 trace。

| 源码范围 | 设备算子类型 | 原生次数 | Attention 版次数 | 原生累计 ms | Attention 版累计 ms | 差值 ms | 原生单次 μs | Attention 版单次 μs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| attention_kda_train | fused_sigmoid_gating_delta_rule_update_kernel | 0 | 240 | 0.000 | 1278.956 | +1278.956 | — | 5328.982 |
| attention_recurrence_train | fused_sigmoid_gating_delta_rule_update_kernel | 0 | 240 | 0.000 | 1278.956 | +1278.956 | — | 5328.982 |
| attention_kda_train | ChunkKdaFwd | 144 | 72 | 170.768 | 85.616 | -85.153 | 1185.891 | 1189.106 |
| attention_recurrence_train | ChunkKdaFwd | 144 | 72 | 170.768 | 85.616 | -85.153 | 1185.891 | 1189.106 |
| attention_paged_train | SparseFlashAttention | 16 | 88 | 133.298 | 106.758 | -26.540 | 8331.155 | 1213.159 |
| attention_sparse_layer_train | SparseFlashAttention | 16 | 88 | 133.298 | 106.758 | -26.540 | 8331.155 | 1213.159 |
| attention_conv_train | Transpose | 144 | 552 | 0.753 | 20.980 | +20.228 | 5.227 | 38.008 |
| attention_kda_train | Transpose | 180 | 570 | 1.187 | 21.205 | +20.017 | 6.597 | 37.201 |
| attention_kda_train | Conv2DV2 | 0 | 240 | 0.000 | 14.796 | +14.796 | — | 61.651 |
| attention_conv_train | Conv2DV2 | 0 | 240 | 0.000 | 14.796 | +14.796 | — | 61.651 |
| attention_kda_train | ConcatD | 0 | 192 | 0.000 | 11.201 | +11.201 | — | 58.340 |
| attention_conv_train | ConcatD | 0 | 144 | 0.000 | 9.835 | +9.835 | — | 68.300 |
| attention_kda_train | Slice | 0 | 672 | 0.000 | 8.521 | +8.521 | — | 12.680 |
| attention_conv_train | Slice | 0 | 312 | 0.000 | 5.738 | +5.738 | — | 18.391 |
| attention_conv_train | MatMulV3 | 144 | 384 | 68.861 | 73.515 | +4.654 | 478.199 | 191.445 |
| attention_kda_train | ChunkKdaFwdPrepare | 12 | 6 | 8.981 | 4.478 | -4.503 | 748.377 | 746.299 |
| attention_recurrence_train | ChunkKdaFwdPrepare | 12 | 6 | 8.981 | 4.478 | -4.503 | 748.377 | 746.299 |
| attention_kda_train | Swish | 0 | 240 | 0.000 | 3.798 | +3.798 | — | 15.824 |
| attention_conv_train | Swish | 0 | 240 | 0.000 | 3.798 | +3.798 | — | 15.824 |
| attention_kda_train | CausalConv1d | 144 | 72 | 7.063 | 3.603 | -3.460 | 49.046 | 50.035 |
| attention_conv_train | CausalConv1d | 144 | 72 | 7.063 | 3.603 | -3.460 | 49.046 | 50.035 |
| attention_index_train | MatMulV3BatchInvariant | 0 | 64 | 0.000 | 2.820 | +2.820 | — | 44.057 |
| attention_sparse_layer_train | MatMulV3BatchInvariant | 0 | 64 | 0.000 | 2.820 | +2.820 | — | 44.057 |
| attention_recurrence_train | Slice | 0 | 360 | 0.000 | 2.783 | +2.783 | — | 7.730 |
| attention_index_train | MatMulV3 | 64 | 0 | 2.763 | 0.000 | -2.763 | 43.174 | — |
| attention_sparse_layer_train | MatMulV3 | 112 | 48 | 25.903 | 23.149 | -2.754 | 231.277 | 482.266 |
| attention_sparse_layer_train | AsStrided | 16 | 96 | 0.249 | 2.860 | +2.611 | 15.538 | 29.792 |
| attention_paged_train | AsStrided | 0 | 80 | 0.000 | 2.609 | +2.609 | — | 32.613 |
| attention_kda_train | l2norm_fwd_kernel | 96 | 48 | 3.877 | 1.747 | -2.130 | 40.388 | 36.394 |
| attention_recurrence_train | l2norm_fwd_kernel | 96 | 48 | 3.877 | 1.747 | -2.130 | 40.388 | 36.394 |
| attention_sparse_layer_train | Sort | 16 | 88 | 3.155 | 5.135 | +1.980 | 197.211 | 58.352 |
| attention_paged_train | Sort | 16 | 88 | 3.155 | 5.135 | +1.980 | 197.211 | 58.352 |
| attention_kda_train | layer_norm_gated_fwd_kernel | 48 | 72 | 4.101 | 6.031 | +1.930 | 85.431 | 83.757 |
| attention_gate_train | layer_norm_gated_fwd_kernel | 48 | 72 | 4.101 | 6.031 | +1.930 | 85.431 | 83.757 |
| attention_paged_train | ConcatD | 16 | 24 | 0.284 | 2.170 | +1.887 | 17.722 | 90.420 |
| attention_sparse_layer_train | ConcatD | 32 | 40 | 0.487 | 2.373 | +1.885 | 15.227 | 59.314 |
| attention_kda_train | ChunkKdaFwdFinalize | 12 | 6 | 3.314 | 1.668 | -1.646 | 276.144 | 277.971 |
| attention_recurrence_train | ChunkKdaFwdFinalize | 12 | 6 | 3.314 | 1.668 | -1.646 | 276.144 | 277.971 |
| attention_recurrence_train | ZerosLike | 0 | 288 | 0.000 | 1.541 | +1.541 | — | 5.352 |
| attention_recurrence_train | ConcatD | 0 | 48 | 0.000 | 1.366 | +1.366 | — | 28.460 |
| attention_kda_train | ChunkFwdH | 12 | 6 | 2.630 | 1.318 | -1.312 | 219.162 | 219.655 |
| attention_recurrence_train | ChunkFwdH | 12 | 6 | 2.630 | 1.318 | -1.312 | 219.162 | 219.655 |
| attention_kda_train | ZerosLike | 144 | 360 | 0.526 | 1.797 | +1.271 | 3.655 | 4.993 |
| attention_paged_train | Transpose | 16 | 8 | 2.089 | 1.072 | -1.017 | 130.549 | 134.000 |
| attention_sparse_layer_train | Transpose | 80 | 72 | 6.556 | 5.568 | -0.988 | 81.947 | 77.332 |
| attention_paged_train | Slice | 16 | 168 | 0.080 | 1.003 | +0.924 | 4.983 | 5.972 |
| attention_sparse_layer_train | Slice | 64 | 216 | 0.529 | 1.451 | +0.922 | 8.270 | 6.718 |
| attention_sparse_layer_train | SelectV2 | 160 | 360 | 4.683 | 3.812 | -0.872 | 29.272 | 10.589 |
| attention_paged_train | SelectV2 | 80 | 280 | 4.305 | 3.437 | -0.868 | 53.810 | 12.276 |
| attention_sparse_layer_train | ZerosLike | 352 | 496 | 0.794 | 1.343 | +0.549 | 2.257 | 2.707 |
| attention_paged_train | ZerosLike | 32 | 176 | 0.204 | 0.752 | +0.547 | 6.386 | 4.271 |
| attention_paged_train | GreaterEqual | 32 | 176 | 0.424 | 0.876 | +0.453 | 13.235 | 4.978 |
| attention_sparse_layer_train | GreaterEqual | 112 | 256 | 0.747 | 1.196 | +0.449 | 6.668 | 4.673 |
| attention_paged_train | GatherElements | 16 | 88 | 0.471 | 0.920 | +0.449 | 29.413 | 10.453 |
| attention_sparse_layer_train | GatherElements | 16 | 88 | 0.471 | 0.920 | +0.449 | 29.413 | 10.453 |
| attention_paged_train | Sub | 16 | 88 | 0.052 | 0.435 | +0.384 | 3.233 | 4.947 |
| attention_sparse_layer_train | Sub | 16 | 88 | 0.052 | 0.435 | +0.384 | 3.233 | 4.947 |
| attention_sparse_layer_train | Cast | 288 | 360 | 0.964 | 1.334 | +0.370 | 3.349 | 3.706 |
| attention_paged_train | Cast | 16 | 88 | 0.182 | 0.540 | +0.358 | 11.360 | 6.138 |
| attention_sparse_layer_train | Range | 272 | 416 | 0.554 | 0.905 | +0.351 | 2.035 | 2.175 |
| attention_paged_train | Range | 32 | 176 | 0.092 | 0.441 | +0.349 | 2.889 | 2.506 |
| attention_conv_train | ZerosLike | 144 | 72 | 0.526 | 0.256 | -0.270 | 3.655 | 3.558 |
| attention_paged_train | ViewCopy | 32 | 16 | 0.535 | 0.266 | -0.268 | 16.705 | 16.640 |
| attention_sparse_layer_train | ViewCopy | 112 | 96 | 1.022 | 0.757 | -0.265 | 9.122 | 7.886 |
| attention_kda_train | MatMulV3 | 432 | 432 | 96.934 | 96.677 | -0.256 | 224.383 | 223.790 |
| attention_sparse_layer_train | PadV3 | 32 | 96 | 0.353 | 0.597 | +0.244 | 11.027 | 6.219 |
| attention_paged_train | PadV3 | 32 | 96 | 0.353 | 0.597 | +0.244 | 11.027 | 6.219 |
| attention_paged_train | LogicalAnd | 16 | 88 | 0.103 | 0.344 | +0.242 | 6.411 | 3.914 |
| attention_sparse_layer_train | LogicalAnd | 16 | 88 | 0.103 | 0.344 | +0.242 | 6.411 | 3.914 |
| attention_recurrence_train | Transpose | 36 | 18 | 0.435 | 0.225 | -0.210 | 12.078 | 12.476 |
| attention_sparse_layer_train | Fill | 176 | 296 | 0.424 | 0.632 | +0.208 | 2.412 | 2.137 |
| attention_sparse_layer_train | Add | 192 | 256 | 0.608 | 0.802 | +0.194 | 3.169 | 3.135 |
| attention_paged_train | Fill | 80 | 200 | 0.154 | 0.348 | +0.194 | 1.924 | 1.739 |
| attention_paged_train | Add | 32 | 96 | 0.100 | 0.292 | +0.192 | 3.130 | 3.042 |
| attention_paged_train | Less | 32 | 96 | 0.363 | 0.549 | +0.187 | 11.335 | 5.721 |
| attention_sparse_layer_train | Less | 32 | 96 | 0.363 | 0.549 | +0.187 | 11.335 | 5.721 |
| attention_paged_train | ReduceAny | 16 | 8 | 0.141 | 0.072 | -0.069 | 8.836 | 9.027 |
| attention_sparse_layer_train | ReduceAny | 16 | 8 | 0.141 | 0.072 | -0.069 | 8.836 | 9.027 |
| attention_paged_train | BroadcastTo | 32 | 16 | 0.094 | 0.045 | -0.049 | 2.924 | 2.803 |
| attention_sparse_layer_train | BroadcastTo | 32 | 16 | 0.094 | 0.045 | -0.049 | 2.924 | 2.803 |
| attention_paged_train | FloorMod | 16 | 8 | 0.045 | 0.024 | -0.021 | 2.798 | 2.946 |
| attention_sparse_layer_train | FloorMod | 16 | 8 | 0.045 | 0.024 | -0.021 | 2.798 | 2.946 |
| attention_index_train | Fill | 96 | 96 | 0.271 | 0.285 | +0.014 | 2.818 | 2.964 |
| attention_index_train | Cast | 272 | 272 | 0.783 | 0.794 | +0.012 | 2.877 | 2.920 |
| attention_sparse_layer_train | PoolKeyIndexer | 80 | 80 | 2.481 | 2.491 | +0.011 | 31.007 | 31.141 |
| attention_index_train | PoolKeyIndexer | 80 | 80 | 2.481 | 2.491 | +0.011 | 31.007 | 31.141 |
| attention_sparse_layer_train | BatchMatMulV3 | 32 | 32 | 4.241 | 4.250 | +0.009 | 132.529 | 132.823 |
| attention_sparse_layer_train | _prepare_nonempty_keypool_inputs_kernel | 80 | 80 | 0.565 | 0.557 | -0.008 | 7.063 | 6.967 |
| attention_index_train | _prepare_nonempty_keypool_inputs_kernel | 80 | 80 | 0.565 | 0.557 | -0.008 | 7.063 | 6.967 |
| attention_sparse_layer_train | _kpool_assemble_softmax_rotate_write_cache_kernel | 80 | 80 | 0.581 | 0.588 | +0.007 | 7.262 | 7.354 |
| attention_index_train | _kpool_assemble_softmax_rotate_write_cache_kernel | 80 | 80 | 0.581 | 0.588 | +0.007 | 7.262 | 7.354 |
| attention_sparse_layer_train | _pack_indices_kernel | 80 | 80 | 0.814 | 0.819 | +0.005 | 10.178 | 10.242 |
| attention_index_train | _pack_indices_kernel | 80 | 80 | 0.814 | 0.819 | +0.005 | 10.178 | 10.242 |
| attention_index_train | SelectV2 | 80 | 80 | 0.379 | 0.375 | -0.004 | 4.733 | 4.684 |
| attention_index_train | ViewCopy | 80 | 80 | 0.487 | 0.491 | +0.004 | 6.089 | 6.136 |
| attention_sparse_layer_train | RmsNorm | 32 | 32 | 0.247 | 0.251 | +0.003 | 7.729 | 7.837 |
| attention_index_train | GreaterEqual | 80 | 80 | 0.323 | 0.320 | -0.003 | 4.041 | 4.001 |
| attention_kda_train | Cast | 48 | 48 | 0.221 | 0.224 | +0.003 | 4.599 | 4.657 |
| attention_kda_train | Sigmoid | 48 | 48 | 0.257 | 0.254 | -0.003 | 5.353 | 5.297 |
| attention_index_train | Range | 240 | 240 | 0.461 | 0.464 | +0.003 | 1.922 | 1.932 |
| attention_index_train | Add | 160 | 160 | 0.508 | 0.510 | +0.002 | 3.177 | 3.190 |
| attention_sparse_layer_train | LayerNormV4 | 16 | 16 | 0.088 | 0.090 | +0.001 | 5.530 | 5.617 |
| attention_index_train | LayerNormV4 | 16 | 16 | 0.088 | 0.090 | +0.001 | 5.530 | 5.617 |
| attention_index_train | ZerosLike | 320 | 320 | 0.590 | 0.591 | +0.001 | 1.844 | 1.848 |
| attention_index_train | Mul | 96 | 96 | 0.219 | 0.220 | +0.001 | 2.283 | 2.292 |
| attention_sparse_layer_train | Mul | 96 | 96 | 0.219 | 0.220 | +0.001 | 2.283 | 2.292 |

设备专用 kernel 的下表按名称和输入形状汇总全采样窗口，用于核对源码范围以外的图重放。推理调度形状不同时，表内保留两端各自的调用次数和单次均值。

| 设备 kernel | 输入形状 | 输入类型 | 原生次数 | Attention 版次数 | 原生单次 μs | Attention 版单次 μs |
|---|---|---|---:|---:|---:|---:|
| fused_sigmoid_gating_delta_rule_update_kernel | "64;1,885,64,128;8192;1,885,64,128;1,885,64,128" | FLOAT;DT_BF16;FLOAT;65535;65 | 0 | 48 | — | 7788.557 |
| fused_sigmoid_gating_delta_rule_update_kernel | "64;1,716,64,128;8192;1,716,64,128;1,716,64,128" | FLOAT;DT_BF16;FLOAT;65535;65 | 0 | 48 | — | 6305.228 |
| fused_sigmoid_gating_delta_rule_update_kernel | "64;1,710,64,128;8192;1,710,64,128;1,710,64,128" | FLOAT;DT_BF16;FLOAT;65535;65 | 0 | 48 | — | 6251.541 |
| fused_sigmoid_gating_delta_rule_update_kernel | "64;1,668,64,128;8192;1,668,64,128;1,668,64,128" | FLOAT;DT_BF16;FLOAT;65535;65 | 0 | 48 | — | 5883.444 |
| SparseFlashAttentionGrad | "3584,64,512;4096,1,512;3584,1,3072;3584,64,512;3584,64,512;1,3584,64;1,3584,64;;4096,1,512;1;1;3584,64,64;4096,1,64" | DT_BF16;DT_BF16;INT32;DT_BF16;DT_BF16;FLOAT;FLOAT;DT_UNDEFINED;DT_BF16;INT32;INT32;DT_BF16;DT_BF16 | 3 | 3 | 38232.441 | 41196.188 |
| SparseFlashAttentionGrad | "3968,64,512;4480,1,512;3968,1,3072;3968,64,512;3968,64,512;1,3968,64;1,3968,64;;4480,1,512;1;1;3968,64,64;4480,1,64" | DT_BF16;DT_BF16;INT32;DT_BF16;DT_BF16;FLOAT;FLOAT;DT_UNDEFINED;DT_BF16;INT32;INT32;DT_BF16;DT_BF16 | 2 | 2 | 42897.443 | 43058.135 |
| SparseFlashAttention | "3584,64,512;4096,1,512;4096,1,512;3584,1,3072;;1;1;3584,64,64;4096,1,64;" | DT_BF16;DT_BF16;DT_BF16;INT32;DT_UNDEFINED;INT32;INT32;DT_BF16;DT_BF16;DT_UNDEFINED | 6 | 3 | 9892.190 | 9876.000 |
| aclnnChunkKdaFwd_KdaChunkForward_ChunkKdaFwd | "1,3584,64,128;1,3584,64,128;1,3584,64,128;1,3584,64,128;1,64,3584;64;8192;6;114" | DT_BF16;DT_BF16;DT_BF16;DT_BF16;FLOAT;FLOAT;FLOAT;INT64;INT64 | 24 | 12 | 2312.255 | 2313.903 |
| aclnnChunkKdaFwd_KdaChunkForward_ChunkKdaFwd | "1,3584,64,128;1,3584,64,128;1,3584,64,128;1,3584,64,128;1,64,3584;64;8192;7;122" | DT_BF16;DT_BF16;DT_BF16;DT_BF16;FLOAT;FLOAT;FLOAT;INT64;INT64 | 48 | 24 | 1152.537 | 1155.470 |
| aclnnChunkKdaBwd_ChunkKdaBwd_ChunkKdaBwd | "1,64,768,128;1,64,768,128;1,64,768,128;1,64,768;1,64,768,128;1,64,768,64;1,64,768,64;1,64,768,128;1,64,768,128;1,64,768,128;1,64,768,128;1,12,64,128,128;1,64,768,128;1,64,768,128;64;64,128" | DT_BF16;DT_BF16;DT_BF16;FLOAT;FLOAT;DT_BF16;DT_BF16;DT_BF16;DT_BF16;DT_BF16;DT_BF16;DT_BF16;DT_BF16;DT_BF16;FLOAT;FLOAT | 48 | 48 | 992.208 | 994.012 |
| aclnnChunkKdaFwd_KdaChunkForward_ChunkKdaFwd | "1,2048,64,128;1,2048,64,128;1,2048,64,128;1,2048,64,128;1,64,2048;64;8192;5;68" | DT_BF16;DT_BF16;DT_BF16;DT_BF16;FLOAT;FLOAT;FLOAT;INT64;INT64 | 48 | 24 | 970.427 | 973.424 |
| SparseFlashAttentionGrad | "2048,64,512;3073,1,512;2048,1,3072;2048,64,512;2048,64,512;1,2048,64;1,2048,64;;3073,1,512;1;1;2048,64,64;3073,1,64" | DT_BF16;DT_BF16;INT32;DT_BF16;DT_BF16;FLOAT;FLOAT;DT_UNDEFINED;DT_BF16;INT32;INT32;DT_BF16;DT_BF16 | 2 | 2 | 22093.681 | 22829.480 |
| SparseFlashAttention | "3968,64,512;4480,1,512;4480,1,512;3968,1,3072;;1;1;3968,64,64;4480,1,64;" | DT_BF16;DT_BF16;DT_BF16;INT32;DT_UNDEFINED;INT32;INT32;DT_BF16;DT_BF16;DT_UNDEFINED | 4 | 2 | 10932.206 | 10929.095 |
| aclnnChunkKdaBwd_ChunkKdaBwd_ChunkKdaBwd | "1,64,896,128;1,64,896,128;1,64,896,128;1,64,896;1,64,896,128;1,64,896,64;1,64,896,64;1,64,896,128;1,64,896,128;1,64,896,128;1,64,896,128;1,14,64,128,128;1,64,896,128;1,64,896,128;64;64,128" | DT_BF16;DT_BF16;DT_BF16;FLOAT;FLOAT;DT_BF16;DT_BF16;DT_BF16;DT_BF16;DT_BF16;DT_BF16;DT_BF16;DT_BF16;DT_BF16;FLOAT;FLOAT | 24 | 24 | 1148.275 | 1148.608 |
| SparseFlashAttention | "2048,64,512;3073,1,512;3073,1,512;2048,1,3072;;1;1;2048,64,64;3073,1,64;" | DT_BF16;DT_BF16;DT_BF16;INT32;DT_UNDEFINED;INT32;INT32;DT_BF16;DT_BF16;DT_UNDEFINED | 4 | 2 | 5630.518 | 5626.920 |
| aclnnChunkKdaBwd_ChunkKdaBwd_ChunkKdaBwd | "1,64,704,128;1,64,704,128;1,64,704,128;1,64,704;1,64,704,128;1,64,704,64;1,64,704,64;1,64,704,128;1,64,704,128;1,64,704,128;1,64,704,128;1,11,64,128,128;1,64,704,128;1,64,704,128;64;64,128" | DT_BF16;DT_BF16;DT_BF16;FLOAT;FLOAT;DT_BF16;DT_BF16;DT_BF16;DT_BF16;DT_BF16;DT_BF16;DT_BF16;DT_BF16;DT_BF16;FLOAT;FLOAT | 24 | 24 | 910.420 | 911.300 |
| CausalConv1dBwd | "3584,8192;3584,8192;4,8192;3584,8192;;;7" | DT_BF16;DT_BF16;DT_BF16;DT_BF16;DT_UNDEFINED;DT_UNDEFINED;INT64 | 18 | 18 | 976.822 | 916.803 |
| CausalConv1dBwd | "3968,8192;3968,8192;4,8192;3968,8192;;;7" | DT_BF16;DT_BF16;DT_BF16;DT_BF16;DT_UNDEFINED;DT_UNDEFINED;INT64 | 18 | 18 | 957.046 | 926.978 |
| CausalConv1dBwd | "2048,8192;2048,8192;4,8192;2048,8192;;;5" | DT_BF16;DT_BF16;DT_BF16;DT_BF16;DT_UNDEFINED;DT_UNDEFINED;INT64 | 18 | 18 | 913.795 | 894.997 |
| SparseFlashAttentionGrad | "1408,64,512;3073,1,512;1408,1,3072;1408,64,512;1408,64,512;1,1408,64;1,1408,64;;3073,1,512;1;1;1408,64,64;3073,1,64" | DT_BF16;DT_BF16;INT32;DT_BF16;DT_BF16;FLOAT;FLOAT;DT_UNDEFINED;DT_BF16;INT32;INT32;DT_BF16;DT_BF16 | 1 | 1 | 15419.977 | 16216.663 |
| SparseFlashAttention | "885,64,512;33,64,1,512;33,64,1,512;885,1,2051;1,33;1;1;885,64,64;33,64,1,64;" | DT_BF16;DT_BF16;DT_BF16;INT32;INT32;INT32;INT32;DT_BF16;DT_BF16;DT_UNDEFINED | 0 | 16 | — | 864.350 |
| aclnnChunkKdaFwd_KdaChunkForward_ChunkKdaFwd | "1,1408,64,128;1,1408,64,128;1,1408,64,128;1,1408,64,128;1,64,1408;64;8192;4;48" | DT_BF16;DT_BF16;DT_BF16;DT_BF16;FLOAT;FLOAT;FLOAT;INT64;INT64 | 24 | 12 | 557.165 | 562.947 |
| SparseFlashAttention | "716,64,512;33,64,1,512;33,64,1,512;716,1,2051;1,33;1;1;716,64,64;33,64,1,64;" | DT_BF16;DT_BF16;DT_BF16;INT32;INT32;INT32;INT32;DT_BF16;DT_BF16;DT_UNDEFINED | 0 | 16 | — | 581.979 |
| SparseFlashAttention | "710,64,512;33,64,1,512;33,64,1,512;710,1,2051;1,33;1;1;710,64,64;33,64,1,64;" | DT_BF16;DT_BF16;DT_BF16;INT32;INT32;INT32;INT32;DT_BF16;DT_BF16;DT_UNDEFINED | 0 | 16 | — | 563.497 |
| CausalConv1dBwd | "3584,8192;3584,8192;4,8192;3584,8192;;;6" | DT_BF16;DT_BF16;DT_BF16;DT_BF16;DT_UNDEFINED;DT_UNDEFINED;INT64 | 9 | 9 | 986.773 | 927.376 |
| CausalConv1dBwd | "1408,8192;1408,8192;4,8192;1408,8192;;;4" | DT_BF16;DT_BF16;DT_BF16;DT_BF16;DT_UNDEFINED;DT_UNDEFINED;INT64 | 9 | 9 | 893.295 | 878.907 |
| SparseFlashAttention | "668,64,512;33,64,1,512;33,64,1,512;668,1,2051;1,33;1;1;668,64,64;33,64,1,64;" | DT_BF16;DT_BF16;DT_BF16;INT32;INT32;INT32;INT32;DT_BF16;DT_BF16;DT_UNDEFINED | 0 | 16 | — | 486.007 |
| SparseFlashAttention | "1408,64,512;3073,1,512;3073,1,512;1408,1,3072;;1;1;1408,64,64;3073,1,64;" | DT_BF16;DT_BF16;DT_BF16;INT32;DT_UNDEFINED;INT32;INT32;DT_BF16;DT_BF16;DT_UNDEFINED | 2 | 1 | 3847.225 | 3848.815 |
| fused_sigmoid_gating_delta_rule_update_kernel | "64;1,44,64,128;8192;1,44,64,128;1,44,64,128" | FLOAT;DT_BF16;FLOAT;65535;65 | 0 | 17 | — | 407.256 |
| aclnnChunkKdaFwdV2_ChunkKdaFwdPrepare_ChunkKdaFwdPrepare | "1,3968,64,128;1,3968,64,128;1,3968,64,128;1,3968,64,128;1,3968,64;64;8192;7;132" | DT_BF16;DT_BF16;DT_BF16;DT_BF16;FLOAT;FLOAT;FLOAT;INT64;INT64 | 6 | 3 | 758.937 | 756.024 |

## serving/prefill

原生及 Attention 版各取得 0 和 0 份 trace。

本阶段缺少成对设备记录。

## serving/decode

原生及 Attention 版各取得 0 和 0 份 trace。

本阶段缺少成对设备记录。

父范围包含子范围，设备时间允许重叠。前向范围外的反向 kernel 可在原始记录中出现；通用 kernel 只有在具备唯一主机到设备关联时才归到具体源码范围。缓存编译、排队和其他主机开销不包含在设备累计时间中。
