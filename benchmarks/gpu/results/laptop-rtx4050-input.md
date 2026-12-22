90 runs

## input / dups27  (reference all_rows)
| method | median step s | tokens/s | time vs ref (paired) | faster in | peak MiB | held-out | max loss gap vs ref | positions/step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all_rows | 0.4043 | 5066 | 1.000 | 0/3 | 4680 | 6.9266 | 0.0e+00 | 2048 |
| dsc_adaptive | 0.3136 | 6531 | 0.776 | 3/3 | 4687 | 6.9266 | 2.9e-06 | 1434 |
| dsc_grouped | 0.3163 | 6476 | 0.782 | 3/3 | 4687 | 6.9266 | 2.9e-06 | 1434 |
| dsc_prefix | 0.3091 | 6627 | 0.747 | 3/3 | 4687 | 6.9266 | 2.9e-06 | 1434 |
| plain_prefix | 0.3499 | 5853 | 0.867 | 3/3 | 4687 | 6.9266 | 1.9e-06 | 1434 |
| torch_unique | 0.3318 | 6173 | 0.821 | 3/3 | 4687 | 6.9266 | 1.9e-06 | 1434 |

## input / prompt384  (reference all_rows)
| method | median step s | tokens/s | time vs ref (paired) | faster in | peak MiB | held-out | max loss gap vs ref | positions/step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all_rows | 0.4077 | 5023 | 1.000 | 0/3 | 4680 | 7.0226 | 0.0e+00 | 2048 |
| dsc_adaptive | 0.3976 | 5151 | 1.002 | 1/3 | 4680 | 7.0226 | 9.5e-07 | 2048 |
| dsc_grouped | 0.4087 | 5011 | 1.023 | 1/3 | 4680 | 7.0226 | 1.9e-06 | 2048 |
| dsc_prefix | 0.2271 | 9017 | 0.551 | 3/3 | 2925 | 7.0226 | 1.9e-06 | 896 |
| plain_prefix | 0.2211 | 9264 | 0.534 | 3/3 | 2994 | 7.0226 | 2.4e-06 | 896 |
| torch_unique | 0.4153 | 4931 | 1.019 | 0/3 | 4680 | 7.0226 | 9.5e-07 | 2048 |

## input / prompt448  (reference all_rows)
| method | median step s | tokens/s | time vs ref (paired) | faster in | peak MiB | held-out | max loss gap vs ref | positions/step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all_rows | 0.4090 | 5008 | 1.000 | 0/3 | 4680 | 7.0091 | 0.0e+00 | 2048 |
| dsc_adaptive | 0.4068 | 5034 | 0.995 | 2/3 | 4680 | 7.0091 | 1.4e-06 | 2048 |
| dsc_grouped | 0.4014 | 5103 | 1.000 | 2/3 | 4680 | 7.0091 | 1.9e-06 | 2048 |
| dsc_prefix | 0.1744 | 11745 | 0.426 | 3/3 | 2608 | 7.0091 | 1.9e-06 | 704 |
| plain_prefix | 0.1856 | 11037 | 0.454 | 3/3 | 2981 | 7.0091 | 2.4e-06 | 704 |
| torch_unique | 0.3898 | 5254 | 0.971 | 2/3 | 4680 | 7.0091 | 1.4e-06 | 2048 |

## input / revisions  (reference all_rows)
| method | median step s | tokens/s | time vs ref (paired) | faster in | peak MiB | held-out | max loss gap vs ref | positions/step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all_rows | 0.3926 | 5217 | 1.000 | 0/3 | 4677 | 6.8931 | 0.0e+00 | 2048 |
| dsc_adaptive | 0.4155 | 4929 | 0.992 | 2/3 | 4677 | 6.8931 | 9.5e-07 | 1792 |
| dsc_grouped | 0.4171 | 4910 | 0.996 | 2/3 | 4677 | 6.8931 | 1.9e-06 | 1792 |
| dsc_prefix | 0.4151 | 4934 | 1.004 | 1/3 | 4677 | 6.8931 | 9.5e-07 | 1792 |
| plain_prefix | 2.3873 | 858 | 6.081 | 1/3 | 4677 | 6.8931 | 1.4e-06 | 1792 |
| torch_unique | 2.2023 | 930 | 5.463 | 1/3 | 4677 | 6.8931 | 1.4e-06 | 1792 |

## input / text  (reference all_rows)
| method | median step s | tokens/s | time vs ref (paired) | faster in | peak MiB | held-out | max loss gap vs ref | positions/step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all_rows | 0.3924 | 5219 | 1.000 | 0/3 | 4677 | 6.3611 | 0.0e+00 | 2048 |
| dsc_adaptive | 0.4059 | 5045 | 1.013 | 0/3 | 4677 | 6.3611 | 9.5e-07 | 2048 |
| dsc_grouped | 0.4068 | 5035 | 1.019 | 0/3 | 4677 | 6.3611 | 9.5e-07 | 2048 |
| dsc_prefix | 0.3889 | 5266 | 0.991 | 2/3 | 4677 | 6.3611 | 9.5e-07 | 2048 |
| plain_prefix | 0.3996 | 5126 | 1.018 | 0/3 | 4677 | 6.3611 | 9.5e-07 | 2048 |
| torch_unique | 0.4110 | 4983 | 1.006 | 1/3 | 4677 | 6.3611 | 4.8e-07 | 2048 |
