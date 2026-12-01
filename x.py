import math
import random
import time
from collections import Counter

import numpy as np

# ---------------------------------------------------------------- constants
ROWS, COLS = 6, 7
YELLOW, RED, DRAW = 1, -1, 2
NAME = {YELLOW: "Yellow", RED: "Red"}
MOVE_ORDER = [3, 2, 4, 1, 5, 0, 6]            # centre first -> more pruning

WIN_SCORE = 100000                            # finished game: w * (WIN_SCORE + empty cells)
IMMEDIATE_WIN = 10000                         # heuristic: side to move can win right now
WEIGHT = np.array([0, 1, 5, 50, 0])           # window value by number of tokens of one colour
CENTER_BONUS = 3
UCT_C = math.sqrt(2)
STATS = Counter()                             # work counters for the AI vs AI summary

# All 69 win windows
WINDOWS = np.array([
    [(r + i * dr) * COLS + (c + i * dc) for i in range(4)]
    for r in range(ROWS) for c in range(COLS) for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1))
    if 0 <= r + 3 * dr < ROWS and 0 <= c + 3 * dc < COLS
])


# ---------------------------------------------------------------- board
class Board:
    def __init__(self):
        self.yellow = np.zeros((ROWS, COLS), dtype=np.int8)   # 1 = Yellow token 
        self.red = np.zeros((ROWS, COLS), dtype=np.int8)      # 1 = Red token
        self.heights = [0] * COLS                             # current tokens numbers in the columns
        self.history = []                                     # columns played
        self.player = YELLOW                                  # side to move

    def layer(self, player):
        return self.yellow if player == YELLOW else self.red

    def valid_moves(self):
        """Columns that are not full."""
        return [c for c in MOVE_ORDER if self.heights[c] < ROWS]

    def drop(self, col):
        self.layer(self.player)[self.heights[col], col] = 1
        self.heights[col] += 1
        self.history.append(col)
        self.player = -self.player

    def undo(self):
        col = self.history.pop()
        self.player = -self.player
        self.heights[col] -= 1
        self.layer(self.player)[self.heights[col], col] = 0

    def last_move_wins(self):
        """Check for fast wins after the last token in each of the 4 directions"""
        if not self.history:
            return False
        col = self.history[-1]
        row = self.heights[col] - 1
        layer = self.layer(-self.player)                      # the player who just moved
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            count = 1
            for sign in (1, -1):
                r, c = row + sign * dr, col + sign * dc
                while 0 <= r < ROWS and 0 <= c < COLS and layer[r, c]:
                    count += 1
                    r, c = r + sign * dr, c + sign * dc
            if count >= 4:
                return True
        return False

    def result(self):
        """Winner (YELLOW / RED), DRAW if the board is full, otherwise None."""
        if self.last_move_wins():
            return -self.player
        return DRAW if len(self.history) == ROWS * COLS else None

    def __str__(self):
        grid = np.full((ROWS, COLS), ".")
        grid[self.yellow == 1] = "Y"
        grid[self.red == 1] = "R"
        rows = ["| " + " ".join(row) + " |" for row in grid[::-1]]
        return "\n".join(rows + ["+" + "-" * 15 + "+", "  " + " ".join(str(c + 1) for c in range(COLS))])


# ---------------------------------------------------------------- heuristic
def can_win_now(board, y_count, r_count):
    """Can the side to move complete four in a row with one move?"""
    own, other = (y_count, r_count) if board.player == YELLOW else (r_count, y_count) # r_count, y_count are matrix
    own_cells = board.layer(board.player).ravel()
    for w in np.flatnonzero((own == 3) & (other == 0)):
        for cell in WINDOWS[w]:
            if not own_cells[cell] and board.heights[cell % COLS] == cell // COLS:
                return True
    return False


def evaluate(board):
    """H(s) for a non-terminal state: positive for Yellow and negative for Red"""
    y = board.yellow.ravel()[WINDOWS].sum(axis=1)             # Yellow tokens in each window
    r = board.red.ravel()[WINDOWS].sum(axis=1)                # Red tokens in each window
    if can_win_now(board, y, r):
        return board.player * IMMEDIATE_WIN
    windows = (WEIGHT[y] * (r == 0)).sum() - (WEIGHT[r] * (y == 0)).sum()   # mixed windows count 0
    centre = board.yellow[:, 3].sum() - board.red[:, 3].sum()
    return int(windows + CENTER_BONUS * centre)


def terminal_score(board, result):
    """Score of a finished game (faster wins score higher)."""
    return 0 if result == DRAW else result * (WIN_SCORE + ROWS * COLS - len(board.history))


# ---------------------------------------------------------------- alpha-beta
def alphabeta(board, depth, alpha, beta):
    """Depth-limited minimax with alpha-beta pruning. Returns (best column, value)."""
    STATS["nodes"] += 1
    result = board.result()
    if result is not None:
        return None, terminal_score(board, result)
    if depth == 0:
        STATS["evaluations"] += 1
        return None, evaluate(board)

    maximizing = board.player == YELLOW
    best_col, value = None, -math.inf if maximizing else math.inf
    for col in board.valid_moves():
        board.drop(col)
        score = alphabeta(board, depth - 1, alpha, beta)[1]
        board.undo()
        if (maximizing and score > value) or (not maximizing and score < value):
            best_col, value = col, score
        if maximizing:
            alpha = max(alpha, value)
        else:
            beta = min(beta, value)
        if alpha >= beta:
            STATS["cutoffs"] += 1
            break
    return best_col, value


def alphabeta_move(board, depth):
    return alphabeta(board, depth, -math.inf, math.inf)[0]


# ---------------------------------------------------------------- MCTS
class Node:
    def __init__(self, move, parent, mover, untried):
        self.move, self.parent, self.mover = move, parent, mover   # mover = player who played `move`
        self.untried, self.children = untried, []
        self.visits, self.wins = 0, 0.0                            # win = 1, draw = 0.5


def uct_child(node):
    return max(node.children, key=lambda ch: ch.wins / ch.visits
               + UCT_C * math.sqrt(math.log(node.visits) / ch.visits))


def mcts_move(board, simulations):
    root = Node(None, None, -board.player, board.valid_moves())
    STATS["simulations"] += simulations
    start_len = len(board.history)

    for _ in range(simulations):
        node = root
        while not node.untried and node.children:                  # 1. selection (UCT)
            node = uct_child(node)
            board.drop(node.move)
        if node.untried:                                           # 2. expansion
            col = node.untried.pop(random.randrange(len(node.untried)))
            mover = board.player
            board.drop(col)
            child = Node(col, node, mover, [] if board.result() is not None else board.valid_moves())
            node.children.append(child)
            node = child
        result = board.result()
        while result is None:                                      # 3. random playout
            board.drop(random.choice(board.valid_moves()))
            result = board.result()
        while node is not None:                                    # 4. backpropagation
            node.visits += 1
            node.wins += 0.5 if result == DRAW else (result == node.mover)
            node = node.parent
        while len(board.history) > start_len:                      # restore the real board
            board.undo()

    return max(root.children, key=lambda ch: ch.visits).move


# ---------------------------------------------------------------- game loop and menu
MODES = {   # mode: (title, Yellow's player, Red's player)
    1: ("AI (Alpha-Beta) vs Human", "alphabeta", "human"),
    2: ("AI (MCTS) vs Human", "mcts", "human"),
    3: ("AI (Alpha-Beta) vs AI (MCTS)", "alphabeta", "mcts"),
    4: ("AI (MCTS) vs AI (MCTS)", "mcts", "mcts"),
    5: ("AI (Alpha-Beta) vs AI (Alpha-Beta)", "alphabeta", "alphabeta"),
}
SETTINGS = {"alphabeta": ("depth k", (2, 6, 10)), "mcts": ("simulations s", (100, 1000, 2000))}


def ask_choice(prompt, choices):
    """Keep asking until the user types one of the allowed numbers."""
    while True:
        text = input(prompt).strip()
        if text.isdigit() and int(text) in choices:
            return int(text)
        print("Please enter one of:", ", ".join(map(str, choices)))


def human_move(board):
    return ask_choice(f"{NAME[board.player]}, choose a column (1-{COLS}): ",
                      [c + 1 for c in range(COLS) if board.heights[c] < ROWS]) - 1


def make_player(kind, setting):
    """Returns (label, function(board) -> column)."""
    if kind == "alphabeta":
        return f"Alpha-Beta k={setting}", lambda board: alphabeta_move(board, setting)
    if kind == "mcts":
        return f"MCTS s={setting}", lambda board: mcts_move(board, setting)
    return "Human", human_move


def print_summary(players, records, board, result):
    """AI vs AI report: outcome, time and work of each player."""
    outcome = "Draw" if result == DRAW else f"{NAME[result]} wins"
    print(f"\n=== AI vs AI SUMMARY: {outcome} after {len(board.history)} moves ===")
    for colour in (YELLOW, RED):
        times = records[colour]["times"]
        print(f"\n{NAME[colour]} - {players[colour][0]}")
        print(f"  time: total {sum(times):.3f}s, average {sum(times) / len(times):.4f}s per move")
        print(f"  work: {dict(records[colour]['work'])}")
        print("  columns chosen: " + "  ".join(f"{c + 1}:{records[colour]['columns'][c]}" for c in range(COLS)))


def play(players):
    board = Board()
    records = {c: {"times": [], "columns": Counter(), "work": Counter()} for c in (YELLOW, RED)}
    print("\n" + str(board))
    while True:
        who = board.player
        label, choose = players[who]
        STATS.clear()
        start = time.perf_counter()
        col = choose(board)
        elapsed = time.perf_counter() - start

        board.drop(col)
        records[who]["times"].append(elapsed)
        records[who]["columns"][col] += 1
        records[who]["work"].update(STATS)
        print(f"\nMove {len(board.history)}: {NAME[who]} [{label}] -> column {col + 1} ({elapsed:.2f}s)")
        print(board)

        result = board.result()
        if result is not None:
            print("\nDraw!" if result == DRAW else f"\n{NAME[result]} wins!")
            if all(label != "Human" for label, _ in players.values()):
                print_summary(players, records, board, result)
            return


def main():
    print("CONNECT FOUR\n")
    for number, (title, _, _) in MODES.items():
        print(f"  {number}. {title}")
    kinds = list(MODES[ask_choice("\nChoose a mode (1-5): ", MODES)][1:])   # [Yellow's kind, Red's kind]

    # In human modes the list is [AI, human]; swap it if the human wants to play first (Yellow).
    if "human" in kinds and ask_choice("Do you want to play first as Yellow? (1 = yes, 2 = no): ", (1, 2)) == 1:
        kinds.reverse()

    players = {}
    for colour, kind in zip((YELLOW, RED), kinds):
        setting = None
        if kind in SETTINGS:
            name, choices = SETTINGS[kind]
            setting = ask_choice(f"{NAME[colour]} {name} {choices}: ", choices)
        players[colour] = make_player(kind, setting)
    play(players)


if __name__ == "__main__":
    main()
