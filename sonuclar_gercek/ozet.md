# Sonuç özeti (10 görüntü)

## Bozulma × yöntem ortalamaları

| bozulma     | yontem      |    PSNR |   SSIM |   entropi |   kontrast |   ort_gradyan |    EME |
|:------------|:------------|--------:|-------:|----------:|-----------:|--------------:|-------:|
| temiz       | bozuk       | nan     |  1     |     7.158 |      0.247 |         2.743 |  1.596 |
| temiz       | histeq      |  19.339 |  0.834 |     6.878 |      0.291 |         4.853 |  2.468 |
| temiz       | clahe_sabit |  22.041 |  0.873 |     7.503 |      0.226 |         5.655 |  2.399 |
| temiz       | uyarlamali  | nan     |  1     |     7.158 |      0.247 |         2.743 |  1.596 |
| fog         | bozuk       |  12.292 |  0.776 |     5.713 |      0.064 |         0.683 |  0.176 |
| fog         | histeq      |  16.795 |  0.784 |     5.639 |      0.288 |         3.464 |  1.753 |
| fog         | clahe_sabit |  12.415 |  0.806 |     6.194 |      0.077 |         1.812 |  0.489 |
| fog         | uyarlamali  |  15.436 |  0.773 |     7.391 |      0.17  |         4.104 |  1.655 |
| smoke       | bozuk       |  17.928 |  0.859 |     6.694 |      0.151 |         1.501 |  0.562 |
| smoke       | histeq      |  18.284 |  0.822 |     6.436 |      0.289 |         3.87  |  1.858 |
| smoke       | clahe_sabit |  16.326 |  0.846 |     6.982 |      0.147 |         3.376 |  1.122 |
| smoke       | uyarlamali  |  18.125 |  0.859 |     7.175 |      0.18  |         3.266 |  1.228 |
| noise       | bozuk       |  25.539 |  0.33  |     7.528 |      0.25  |        16.693 |  8.902 |
| noise       | histeq      |  17.624 |  0.236 |     7.272 |      0.297 |        27.106 | 11.743 |
| noise       | clahe_sabit |  16.099 |  0.124 |     7.704 |      0.227 |        37     | 12.6   |
| noise       | uyarlamali  |  36.747 |  0.921 |     7.127 |      0.244 |         2.576 |  1.253 |
| lowcontrast | bozuk       |  18.54  |  0.868 |     6.224 |      0.128 |         1.451 |  0.484 |
| lowcontrast | histeq      |  19.61  |  0.821 |     6.111 |      0.291 |         4.917 |  2.429 |
| lowcontrast | clahe_sabit |  18.107 |  0.877 |     6.839 |      0.139 |         3.493 |  1.129 |
| lowcontrast | uyarlamali  |  26.236 |  0.936 |     7.317 |      0.232 |         4.425 |  1.977 |
| night       | bozuk       |   9.556 |  0.36  |     6.788 |      0.158 |         9.313 | 10.814 |
| night       | histeq      |  16.392 |  0.269 |     6.626 |      0.311 |        23.424 | 13.185 |
| night       | clahe_sabit |  11.733 |  0.208 |     7.152 |      0.188 |        22.434 | 13.486 |
| night       | uyarlamali  |  17.319 |  0.83  |     6.941 |      0.188 |         4.184 |  1.807 |

## Otonom koşul tespiti doğruluğu

| bozulma     |   kosul_tespit_dogrulugu |
|:------------|-------------------------:|
| temiz       |                      1   |
| fog         |                      1   |
| smoke       |                      0.8 |
| noise       |                      1   |
| lowcontrast |                      1   |
| night       |                      1   |

## Uyarlamalı yöntemin en sık seçtiği adımlar

| bozulma     | adimlar                                                                    |   adet |
|:------------|:---------------------------------------------------------------------------|-------:|
| fog         | global_germe > yerel_sis_giderme(a=0.60) > CLAHE(clip=2.0)                 |     10 |
| lowcontrast | global_germe > CLAHE(clip=1.9)                                             |      7 |
| lowcontrast | global_germe > CLAHE(clip=2.0)                                             |      3 |
| night       | cizgi_giderme > gurultu_azaltma(sigma=6.7) > gamma(0.52) > CLAHE(clip=1.4) |      3 |
| night       | cizgi_giderme > gurultu_azaltma(sigma=6.4) > gamma(0.51) > CLAHE(clip=1.4) |      1 |
| noise       | cizgi_giderme > gurultu_azaltma(sigma=12.4)                                |     10 |
| smoke       | degisiklik_yok                                                             |      2 |
| smoke       | global_germe > CLAHE(clip=1.8)                                             |      2 |
| temiz       | degisiklik_yok                                                             |     10 |
