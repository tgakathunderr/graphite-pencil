# Graphite Pencil: final exam

Settings chosen on development plants: 8 presets, held 4 h, small memory.

Money a day; lower is better, and below zero is profit. Means over three brains, or three DQNs.

## pumps

| Test | pencil, frozen | pencil, on the job | tuned rule (preset 2) | dqn 0.85, frozen | dqn 0.85, on the job | chance | the plant's operators | knows the future | best preset in hindsight |
|---|---|---|---|---|---|---|---|---|---|
| as it is | 564.5 | 568.1 | 555.1 | 573.3 | 572.8 | 581.5 | 567.7 | 515.7 | 555.1 |
| pump 1 worn | 584.1 | 579.3 | 555.2 | 567.9 | 569.4 | 619.2 |  | 522.4 | 555.2 |
| pump 2 worn | 577.5 | 576.3 | 678.5 | 573.0 | 569.6 | 611.0 |  | 515.7 | 570.1 |
| pumps 2 and 4 worn | 571.7 | 576.2 | 678.5 | 589.1 | 589.3 | 660.0 |  | 524.5 | 570.1 |
| cheap power at midday | 525.0 | 530.7 | 535.9 | 538.5 | 538.4 | 561.8 |  | 493.0 | 535.9 |
| cheap power at midday, pump 2 worn | 523.4 | 533.3 | 653.4 | 536.3 | 538.1 | 590.2 |  | 493.0 | 541.1 |
| demand down 15% | 456.4 | 457.5 | 450.9 | 463.1 | 464.8 | 476.1 |  | 418.2 | 450.9 |
| random plant 1 | 503.8 | 511.9 | 583.4 | 517.1 | 521.4 | 579.7 |  |  | 516.3 |
| random plant 2 | 578.6 | 577.6 | 546.0 | 617.7 | 617.7 | 680.8 |  |  | 546.0 |
| random plant 3 | 495.6 | 495.9 | 475.0 | 495.7 | 504.2 | 541.4 |  |  | 475.0 |
| random plant 4 | 674.3 | 675.7 | 675.5 | 682.1 | 681.8 | 728.5 |  |  | 672.2 |
| random plant 5 | 422.0 | 416.4 | 418.4 | 405.7 | 407.3 | 478.2 |  |  | 418.4 |
| **mean** | **539.8** | **541.6** | **567.2** | **546.6** | **547.9** | **592.4** |  |  | **533.9** |

## shop

| Test | pencil, frozen | pencil, on the job | tuned rule (preset 2) | dqn 0.99, frozen | dqn 0.99, on the job | chance | best preset in hindsight |
|---|---|---|---|---|---|---|---|
| random shop 1 | -17.9 | -17.9 | -18.8 | -18.1 | -18.0 | -17.8 | -18.8 |
| random shop 2 | -16.1 | -16.0 | -16.4 | -16.2 | -16.2 | -15.6 | -16.4 |
| random shop 3 | -15.7 | -15.7 | -16.6 | -16.0 | -15.9 | -15.6 | -16.6 |
| random shop 4 | -4.7 | -4.7 | -4.4 | -4.6 | -4.6 | -4.4 | -4.9 |
| random shop 5 | -8.2 | -8.2 | -8.1 | -8.2 | -8.1 | -8.0 | -8.3 |
| **mean** | **-12.5** | **-12.5** | **-12.8** | **-12.6** | **-12.6** | **-12.3** | **-13.0** |

Tank out of its safe range under the pencil: 0.00 minutes a day on average, 0.22 in the worst test.
