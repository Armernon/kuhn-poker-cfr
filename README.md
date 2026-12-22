# Solving Kuhn Poker with Counterfactual Regret Minimization

Python implementation of CFR that learns an equilibrium strategy for Kuhn poker.

## The game
- A three-card deck (typically King, Queen, and Jack, with no suits). Each player gets one card, and one card stays unused.
- Ante: Both players put 1 chip into the pot.
- Betting: Player 1 can check or bet 1 chip. If Player 1 checks, Player 2 can check or bet 1 (and if they bet, Player 1 can fold or call). If Player 1 bets, Player 2 can fold or call.
- Showdown: If nobody folds, the higher card wins the pot.

## Method
- Regret matching at each of the 12 information sets
- Counterfactual regret weighted by the opponent's reach probability
- Average strategy weighted by the player's own reach probability

## Results
![Results](kuhn_cfr_results.png)

- **Game value convergence:** After 700,000 iterations, Player 1's average value is **-0.0564**, closely matching the theoretical Nash Equilibrium value of **-1/18 ≈ -0.0556**.
- **P1 opening strategy (`1` & `3`):** `P(bet | K) ≈ 0.561` and `P(bet | J) ≈ 0.183`. Theory predicts `P(bet | K) = 3 × P(bet | J)` (`3 × 0.183 = 0.549`), matching the learned strategy closely.
- **P2 calling with a Queen facing a bet (`2b`):** Learned call frequency is **~0.335**, matching the theoretical equilibrium value of **1/3 (~0.333)** required to make Player 1 indifferent between bluffing with a Jack and checking at the root.

## Hand-worked iteration
For the deal P1 = Jack (1), P2 = Queen (2) starting with 50/50 strategies (all regrets at zero), working bottom-up updates the regret sums weighted by opponent reach to:

- 1pb: [+0.25, -0.25] (folding loses -1 instead of calling for -2)
- 2p: [-0.125, +0.125] (betting exploits P1's weak hand)
- 2b: [-0.75, +0.75] (big regret for folding the winning Queen)
- 1 (root): [-0.375, +0.375] (bluff-betting loses less than checking; root value is -0.875)

So after just one iteration, P1 learns to fold Jack when facing a bet and bluff slightly more at the root, while P2 leans toward betting/calling with the Queen

## Run it
```bash
pip install numpy matplotlib
python kuhn_cfr.py
```

## Next steps
Leduc poker; exploitability calculation.

## Reference
Neller & Lanctot, *An Introduction to Counterfactual Regret Minimization*.
