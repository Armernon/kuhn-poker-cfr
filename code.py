import random                       #library for random function to shuffle the deck
import numpy as np                  #data analysis library numpy
import matplotlib.pyplot as plt     #graph plotting library matplotlib

PASS = 0
BET = 1
num_action = 2 #size of arrays, since 2 options
node_map = {}  #dictionary from infoset string (like '1pb') to its infosetnode

class infoSetNode:                                  #holds data for one information set
    def __init__(self):
        self.regret_sum = np.zeros(num_action)      #total cfr per action, not affected by reach, and only matters at the moment
        self.strategy_sum = np.zeros(num_action)    #running reach weighted strategy

    def current_strategy(self, my_reach):
    #Calculates current strategy via regret matching and updates running strategy_Sum

        positive = np.maximum(self.regret_sum, 0)   #ignore negative regrets
        total = positive.sum()                      
        if total>0:                                 #normalize total to one to get probabilities
            strategy = positive/total               
        else:                                       #if all probabilities are 0, then each action is normalised to equally likely
            strategy = np.ones(num_action) / num_action
        self.strategy_sum += my_reach*strategy
        return strategy
    
    def average_strategy(self):
    #Returns normalized overall strategy over all iterations (Nash Equillibrium)
        total = self.strategy_sum.sum()
        if total > 0:
            return self.strategy_sum / total
        else:
            return np.ones(num_action) / num_action
        
def terminal_payoff(cards, history):
#Determines payoff from the current players perspective if the last player played a terminating move
        plays = len(history)
        if plays<2:                                         #game cant end in less than 2 actions
            return None
        player = plays%2                                    #whose turn it would be 0 or 1
        opponent = 1 - player
        player_has_higher = cards[player] > cards[opponent]
        if history[-1] == 'p':
            if history == 'pp':                         #Both checked, showdown for 1 chip
                return 1 if player_has_higher else -1   
            return 1                                    #Only possible on (pbp) as (pp) already sorted, so wins 1 chip
        if history[-2:] == 'bb':                        #if both players bet then showdown for 2 chips
            return 2 if player_has_higher else -2
        return None
    
def cfr(cards, history, reach_p0, reach_p1):
#Recursive Counterfactual Regret Minimisation, returns expected utility for current player

        #Base case: last player had a terminal hand
        payoff = terminal_payoff(cards, history)
        if payoff is not None:                             
             return payoff


        #Identify current player and create or identify running node for info set
        player = len(history)%2
        info_Set = str(cards[player]) + history
        if info_Set not in node_map:
             node_map[info_Set] = infoSetNode()
        node = node_map[info_Set]

        my_reach = reach_p0 if player == 0 else reach_p1
        opp_reach = reach_p1 if player == 0 else reach_p0

        strategy = node.current_strategy(my_reach)

        #Recursively compute expected value (EV) for each possible action
        action_values = np.zeros(num_action)
        for action in range(num_action):
            next_history = history + ('p' if action == PASS else 'b')
            if player == 0:
                action_values[action] = -cfr(cards, next_history, reach_p0*strategy[action], reach_p1)
            else:
                action_values[action] = -cfr(cards, next_history, reach_p0, reach_p1*strategy[action])

        #Expected value of node under current strategy
        node_value = np.dot(strategy, action_values)
        #How much better each action was compared to our current action
        regrets = action_values - node_value
        #Weigh regret by opps reaching proboability to that point
        node.regret_sum += opp_reach*regrets



        return node_value

def train(iterations, snapshotevery):
#Runs CFR loop for several iteration, and take snapshots for a graph every fixed iterations
     cards = [1,2,3]    #1= Jack, 2 = Queen, 3 = King
     total_value = 0.0  #running value of expected sum after consecutive moves
     xs, avg_values, bet_J, bet_K = [], [], [], []

     for i in range(1, iterations + 1):
          random.shuffle(cards)
          total_value += cfr(cards, '', 1.0, 1.0)   #adds to the total by expected payoff by each move

          if i % snapshotevery == 0:
               xs.append(i)
               avg_values.append(total_value/i)
               bet_J.append(node_map["1"].average_strategy()[BET])  #P1 Bluff freq with Jack
               bet_K.append(node_map["3"].average_strategy()[BET])  #P1 Value-Bet frequency with king

     return xs, avg_values, bet_J, bet_K


def plotting(xs, avg_values, bet_J, bet_K, final_strategies):
#Generates 3 panel summary chart and downloads it
     fig, axes = plt.subplots(1, 3, figsize = (18, 5))
    #Plot 1: Overal Game value converging to Nash Equillibrium
     axes[0].plot(xs, avg_values, label = "CFR Estimate")
     axes[0].axhline(-1/18, color = "red", linestyle = "--", label = "-1/18 theory")
     axes[0].set_xlabel("Iterations")
     axes[0].set_ylabel("Average value for player 1")
     axes[0].set_title("Game value convergence")
     axes[0].legend()

    #Plot 2: P1's opening bet frequencies (in equillibrium, P(bet |K) = 3*P(bet |J))
     axes[1].plot(xs, bet_J, label="P(bet | J)")
     axes[1].plot(xs, bet_K, label="P(bet | K)")
     axes[1].plot(xs, [3 * x for x in bet_J], linestyle="--", label="3 x P(bet | J)")
     axes[1].set_xlabel("Iterations")
     axes[1].set_ylabel("Probability")
     axes[1].set_title("Player 1 opening strategy")
     axes[1].legend()

    #PLot 3: Plot 3 final P(BET) with all 12 info sets
     names = sorted(final_strategies)
     values  = [final_strategies[n] for n in names]
     axes[2].bar(names, values)
     axes[2].set_ylim(0, 1)
     axes[2].set_xlabel("Information set")
     axes[2].set_ylabel("P(BET)")
     axes[2].set_title("Final Average Strategy")

     plt.tight_layout()
     plt.savefig("kuhn_cfr_results.png", dpi=150)
     plt.show()


if __name__ == "__main__":
    random.seed(0)  #Fixed Seed
    xs, avg_values, bet_J, bet_K = train(700_000, 1000)

    final_strategies = {k: node.average_strategy()[BET] for k, node in node_map.items()}
    print("Average game value for player 1:", avg_values[-1], "(theory: -1/18 =", -1 / 18, ")")
    print(bet_K[-1], bet_J[-1])
    for k in sorted(final_strategies):
        print(k, round(final_strategies[k], 3))

    plotting(xs, avg_values, bet_J, bet_K, final_strategies)
