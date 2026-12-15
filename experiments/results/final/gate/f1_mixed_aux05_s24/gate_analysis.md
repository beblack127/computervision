# Gate analysis: f1_mixed_aux05_s24 (auto-generated)

gate_mode = query; sanity |mix − dump| max = 1.04e-07

## 1. Paths of the same trained model (t2v, 1k-A)

| scoring | R@1 | R@5 | R@10 | MdR | MnR |
|---|---|---|---|---|---|
| mean | 40.9 | 68.5 | 77.9 | 2.0 | 17.8 |
| z_u only (b=1) | 41.8 | 69.8 | 80.0 | 2.0 | 16.5 |
| z_x only (b=0) | 44.1 | 71.3 | 80.6 | 2.0 | 14.7 |
| learned mix | 45.2 | 71.4 | 81.2 | 2.0 | 14.9 |

## 2. Gate b(t) on the test queries

mean 0.498, std 0.045, min 0.366, max 0.670; quantiles q10=0.444, q25=0.467, q50=0.497, q75=0.528, q90=0.556
Spearman(b, words in query) = 0.282

| tercile of b | n | mean b | R@1 mean | R@1 z_u only (b=1) | R@1 z_x only (b=0) | R@1 learned mix |
|---|---|---|---|---|---|---|
| low b (most X-Pool-like) | 334 | 0.449 | 35.9 | 37.1 | 38.0 | 39.5 |
| mid b | 333 | 0.498 | 43.8 | 43.2 | 46.8 | 47.4 |
| high b (most U-Pool-like) | 333 | 0.547 | 42.9 | 45.0 | 47.4 | 48.6 |

| category id | n | mean b | R@1 mix | R@1 z_x |
|---|---|---|---|---|
| 0 | 74 | 0.497 | 39.2 | 35.1 |
| 1 | 18 | 0.496 | 27.8 | 27.8 |
| 2 | 53 | 0.490 | 20.8 | 22.6 |
| 3 | 95 | 0.500 | 36.8 | 35.8 |
| 4 | 58 | 0.485 | 43.1 | 41.4 |
| 5 | 26 | 0.488 | 46.2 | 53.8 |
| 6 | 30 | 0.479 | 30.0 | 33.3 |
| 7 | 122 | 0.489 | 44.3 | 42.6 |
| 8 | 38 | 0.481 | 50.0 | 47.4 |
| 9 | 76 | 0.498 | 48.7 | 44.7 |
| 10 | 46 | 0.499 | 50.0 | 50.0 |
| 11 | 29 | 0.505 | 65.5 | 62.1 |
| 12 | 43 | 0.481 | 53.5 | 51.2 |
| 13 | 58 | 0.498 | 62.1 | 62.1 |
| 14 | 47 | 0.508 | 53.2 | 48.9 |
| 15 | 13 | 0.503 | 61.5 | 61.5 |
| 16 | 64 | 0.533 | 45.3 | 46.9 |
| 17 | 33 | 0.525 | 45.5 | 45.5 |
| 18 | 53 | 0.512 | 45.3 | 41.5 |
| 19 | 24 | 0.488 | 58.3 | 62.5 |

### examples_lowest_b

| b | query | rank mix | rank z_x | rank z_u |
|---|---|---|---|---|
| 0.366 | a woman is smiling | 56 | 58 | 52 |
| 0.372 | a man is sitting on a chair | 7 | 11 | 4 |
| 0.374 | a guy with glasses is standing next to some signs | 1 | 1 | 1 |
| 0.374 | a man with a very red nose | 1 | 1 | 1 |
| 0.385 | a man is holding a coffee mug | 1 | 2 | 1 |
| 0.386 | a man is wearing a cap | 30 | 34 | 24 |
| 0.389 | the band member takes a seat | 9 | 13 | 8 |
| 0.391 | still photos from the 2002 movie the pianist are shown | 1 | 1 | 1 |
| 0.391 | shows a globe and a bunch of people | 6 | 12 | 6 |
| 0.392 | a clip from fox news on the shelby north carolina shooting | 1 | 1 | 1 |

### examples_highest_b

| b | query | rank mix | rank z_x | rank z_u |
|---|---|---|---|---|
| 0.670 | two ladies in a cookery show explain how to marinate chicken already cleaned and ready with salt and cilantro sprigs | 1 | 1 | 1 |
| 0.627 | a guy chops up garlic and pours it over chicken frying in a pan | 1 | 1 | 2 |
| 0.622 | different women in colorful clothing are walking down a runway for a fashion show | 2 | 2 | 2 |
| 0.619 | the tennis players wearing blue and red t shirts and play the tennis in the tennis court at the night time | 2 | 2 | 2 |
| 0.607 | women walking on the stage with different styles of dressing in a fashion show | 4 | 4 | 5 |
| 0.606 | women of a foreign nation comb their hair and perform in traditional costumes | 1 | 1 | 2 |
| 0.605 | models are walking the runway as part of a fashion show | 2 | 2 | 2 |
| 0.605 | models are walking down a short runway | 11 | 13 | 12 |
| 0.603 | behind the scenes in a professional kitchen as the chefs work and the waiters run food can be a very noisy experience | 1 | 1 | 1 |
| 0.602 | a man chopping lobster and taking off the shell | 1 | 1 | 1 |

## 3. Two-stage retrieval (re-rank top-P with the learned mix)

| first stage | P | R@1 | R@5 | R@10 | MnR |
|---|---|---|---|---|---|
| first=z_u (trained, own) | 1 | 41.8 | 69.8 | 80.0 | 16.5 |
| first=z_u (trained, own) | 5 | 44.7 | 69.8 | 80.0 | 16.4 |
| first=z_u (trained, own) | 10 | 45.0 | 70.6 | 80.0 | 16.4 |
| first=z_u (trained, own) | 20 | 45.1 | 71.2 | 80.8 | 16.3 |
| first=z_u (trained, own) | 50 | 45.2 | 71.4 | 81.1 | 16.1 |
| first=z_u (trained, own) | 100 | 45.2 | 71.4 | 81.1 | 15.6 |
| first=mean | 1 | 40.9 | 68.5 | 77.9 | 17.8 |
| first=mean | 5 | 44.8 | 68.5 | 77.9 | 17.8 |
| first=mean | 10 | 44.9 | 70.5 | 77.9 | 17.7 |
| first=mean | 20 | 45.0 | 71.5 | 81.4 | 17.4 |
| first=mean | 50 | 45.3 | 71.4 | 81.2 | 17.1 |
| first=mean | 100 | 45.2 | 71.4 | 81.1 | 16.6 |
