"""
Chess: Human vs AI  and  AI vs AI  (with full visualization)
=============================================================
Requirements:  pip install chess
(Tkinter ships with Python, no other install needed.)

Run:           python chess_ai.py

AI = Minimax (negamax) + Alpha-Beta pruning + Quiescence search
Heuristic evaluation = material + piece-square tables + bishop pair
                       (+ king-safety / king-activity by game phase)

Human vs AI : click one of your pieces -> all its legal moves turn GREEN
              -> click a green square to move. Pawns auto-promote to Queen.
AI vs AI    : the full game plays automatically until checkmate / draw.
"""

import platform
import queue
import random
import threading
import tkinter as tk
from tkinter import messagebox

import chess

# =====================================================================
#                           AI  (HEURISTICS)
# =====================================================================
INF = 10 ** 9
MATE = 100000

PIECE_VALUE = {
    chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
    chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0,
}

# Piece-square tables (from White's point of view, rank 8 on top).
PAWN_T = [
    0, 0, 0, 0, 0, 0, 0, 0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
    5, 5, 10, 25, 25, 10, 5, 5,
    0, 0, 0, 20, 20, 0, 0, 0,
    5, -5, -10, 0, 0, -10, -5, 5,
    5, 10, 10, -20, -20, 10, 10, 5,
    0, 0, 0, 0, 0, 0, 0, 0,
]
KNIGHT_T = [
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20, 0, 0, 0, 0, -20, -40,
    -30, 0, 10, 15, 15, 10, 0, -30,
    -30, 5, 15, 20, 20, 15, 5, -30,
    -30, 0, 15, 20, 20, 15, 0, -30,
    -30, 5, 10, 15, 15, 10, 5, -30,
    -40, -20, 0, 5, 5, 0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
]
BISHOP_T = [
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 10, 10, 5, 0, -10,
    -10, 5, 5, 10, 10, 5, 5, -10,
    -10, 0, 10, 10, 10, 10, 0, -10,
    -10, 10, 10, 10, 10, 10, 10, -10,
    -10, 5, 0, 0, 0, 0, 5, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
]
ROOK_T = [
    0, 0, 0, 0, 0, 0, 0, 0,
    5, 10, 10, 10, 10, 10, 10, 5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    0, 0, 0, 5, 5, 0, 0, 0,
]
QUEEN_T = [
    -20, -10, -10, -5, -5, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 5, 5, 5, 0, -10,
    -5, 0, 5, 5, 5, 5, 0, -5,
    0, 0, 5, 5, 5, 5, 0, -5,
    -10, 5, 5, 5, 5, 5, 0, -10,
    -10, 0, 5, 0, 0, 0, 0, -10,
    -20, -10, -10, -5, -5, -10, -10, -20,
]
KING_MID_T = [
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
    20, 20, 0, 0, 0, 0, 20, 20,
    20, 30, 10, 0, 0, 10, 30, 20,
]
KING_END_T = [
    -50, -40, -30, -20, -20, -30, -40, -50,
    -30, -20, -10, 0, 0, -10, -20, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -30, 0, 0, 0, 0, -30, -30,
    -50, -30, -30, -30, -30, -30, -30, -50,
]
PST = {
    chess.PAWN: PAWN_T, chess.KNIGHT: KNIGHT_T, chess.BISHOP: BISHOP_T,
    chess.ROOK: ROOK_T, chess.QUEEN: QUEEN_T,
}


def evaluate_white(board):
    """Heuristic score in centipawns from WHITE's point of view."""
    pieces = board.piece_map()
    queens = sum(1 for p in pieces.values() if p.piece_type == chess.QUEEN)
    endgame = queens == 0 or len(pieces) <= 12
    score = 0
    bishops = {chess.WHITE: 0, chess.BLACK: 0}

    for sq, p in pieces.items():
        if p.piece_type == chess.KING:
            table = KING_END_T if endgame else KING_MID_T
        else:
            table = PST[p.piece_type]
        idx = chess.square_mirror(sq) if p.color == chess.WHITE else sq
        value = PIECE_VALUE[p.piece_type] + table[idx]
        score += value if p.color == chess.WHITE else -value
        if p.piece_type == chess.BISHOP:
            bishops[p.color] += 1

    if bishops[chess.WHITE] >= 2:
        score += 30
    if bishops[chess.BLACK] >= 2:
        score -= 30
    return score


def evaluate_side(board):
    """Score from the point of view of the side to move."""
    s = evaluate_white(board)
    return s if board.turn == chess.WHITE else -s


def ordered_moves(board, captures_only=False):
    """Move ordering (MVV-LVA, promotions, checks) makes alpha-beta much faster."""
    def key(m):
        s = 0
        if board.is_capture(m):
            victim = board.piece_at(m.to_square)
            vv = PIECE_VALUE[victim.piece_type] if victim else 100  # en passant
            att = PIECE_VALUE[board.piece_at(m.from_square).piece_type]
            s += 10000 + 10 * vv - att
        if m.promotion:
            s += PIECE_VALUE[m.promotion]
        if board.gives_check(m):
            s += 50
        return s

    moves = board.legal_moves
    if captures_only:
        moves = [m for m in moves if board.is_capture(m) or m.promotion]
    return sorted(moves, key=key, reverse=True)


def quiesce(board, alpha, beta, qdepth):
    stand = evaluate_side(board)
    if qdepth <= 0:
        return stand
    if stand >= beta:
        return beta
    alpha = max(alpha, stand)
    for m in ordered_moves(board, captures_only=True):
        board.push(m)
        score = -quiesce(board, -beta, -alpha, qdepth - 1)
        board.pop()
        if score >= beta:
            return beta
        alpha = max(alpha, score)
    return alpha


def negamax(board, depth, alpha, beta, ply):
    if board.is_checkmate():
        return -(MATE - ply)
    if board.is_stalemate() or board.is_insufficient_material():
        return 0
    if depth == 0:
        return quiesce(board, alpha, beta, 4)
    best = -INF
    for m in ordered_moves(board):
        board.push(m)
        score = -negamax(board, depth - 1, -beta, -alpha, ply + 1)
        board.pop()
        if score > best:
            best = score
        alpha = max(alpha, score)
        if alpha >= beta:
            break
    return best


def choose_move(board, depth):
    """Pick the best move for the side to move using the heuristic search."""
    best_move, best_score = None, -INF
    alpha = -INF
    for m in ordered_moves(board):
        board.push(m)
        score = -negamax(board, depth - 1, -INF, -(alpha - 5), 1)  # margin > noise size
        if board.is_repetition(2):           # discourage repeating positions
            score -= 40
        board.pop()
        score += random.uniform(0, 4)        # tiny noise => games vary
        if score > best_score:
            best_score, best_move = score, m
        alpha = max(alpha, score)
    return best_move


# =====================================================================
#                              GUI
# =====================================================================
SQ = 80                      # square size in pixels
MARGIN = 28                  # space for coordinates
BOARD_PX = SQ * 8

LIGHT = "#F0D9B5"
DARK = "#B58863"
C_LAST = "#F6E27A"
C_SELECT = "#6FA8DC"
C_CHECK = "#E05555"
C_MOVE = "#7BD36B"           # legal-move green
C_DOT = "#1E8A2E"

WHITE_FILL, WHITE_EDGE = "#FFFFFF", "#000000"
BLACK_FILL, BLACK_EDGE = "#1B1B1B", "#F2F2F2"

SYMBOL = {
    chess.KING: "\u265A", chess.QUEEN: "\u265B", chess.ROOK: "\u265C",
    chess.BISHOP: "\u265D", chess.KNIGHT: "\u265E", chess.PAWN: "\u265F",
}
_system = platform.system()
PIECE_FONT = ("Segoe UI Symbol" if _system == "Windows"
              else "Apple Symbols" if _system == "Darwin" else "DejaVu Sans")


class ChessApp:
    def __init__(self, root):
        self.root = root
        root.title("Chess - Human vs AI / AI vs AI")
        root.configure(bg="#2b2b2b")
        root.resizable(False, False)

        self.mode = tk.StringVar(value="hva")
        self.human_color = tk.StringVar(value="white")
        self.difficulty = tk.IntVar(value=2)
        self.after_id = None
        self.game_id = 0
        self.show_menu()

    # ------------------------------------------------------------ menu
    def clear(self):
        if self.after_id:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        self.game_id += 1
        for w in self.root.winfo_children():
            w.destroy()

    def show_menu(self):
        self.clear()
        f = tk.Frame(self.root, bg="#2b2b2b", padx=50, pady=40)
        f.pack()
        tk.Label(f, text="\u265A  CHESS  \u2654", font=("Arial", 34, "bold"),
                 bg="#2b2b2b", fg="#F0D9B5").pack(pady=(0, 5))
        tk.Label(f, text="Heuristic Minimax AI", font=("Arial", 13),
                 bg="#2b2b2b", fg="#bbbbbb").pack(pady=(0, 25))

        def group(title, var, options):
            tk.Label(f, text=title, font=("Arial", 12, "bold"), bg="#2b2b2b",
                     fg="white").pack(anchor="w", pady=(10, 2))
            for text, val in options:
                tk.Radiobutton(f, text=text, variable=var, value=val,
                               font=("Arial", 12), bg="#2b2b2b", fg="white",
                               selectcolor="#444444", activebackground="#2b2b2b",
                               activeforeground="white").pack(anchor="w")

        group("Game mode", self.mode,
              [("Human vs AI", "hva"), ("AI vs AI (watch)", "ava")])
        group("You play as (Human vs AI)", self.human_color,
              [("White (moves first)", "white"), ("Black", "black")])
        group("AI strength", self.difficulty,
              [("Easy (depth 1)", 1), ("Medium (depth 2)", 2), ("Hard (depth 3, slower)", 3)])

        tk.Button(f, text="START GAME", font=("Arial", 14, "bold"), bg="#4CAF50",
                  fg="white", padx=20, pady=8, command=self.start_game).pack(pady=25)

    # ------------------------------------------------------------ game
    def start_game(self):
        mode = self.mode.get()
        depth = self.difficulty.get()
        human = chess.WHITE if self.human_color.get() == "white" else chess.BLACK
        self.clear()

        self.board = chess.Board()
        self.depth = depth
        self.is_hva = (mode == "hva")
        self.human = human
        self.flip = self.is_hva and human == chess.BLACK
        self.selected = None
        self.targets = {}
        self.last_move = None
        self.thinking = False
        self.paused = False
        self.game_over = False
        self.q = queue.Queue()
        self.log_line = ""

        main = tk.Frame(self.root, bg="#2b2b2b")
        main.pack(padx=10, pady=10)

        size = BOARD_PX + 2 * MARGIN
        self.canvas = tk.Canvas(main, width=size, height=size, bg="#2b2b2b",
                                highlightthickness=0)
        self.canvas.grid(row=0, column=0)
        self.canvas.bind("<Button-1>", self.on_click)

        side = tk.Frame(main, bg="#2b2b2b", padx=12)
        side.grid(row=0, column=1, sticky="n")

        title = "Human vs AI" if self.is_hva else "AI vs AI"
        tk.Label(side, text=title, font=("Arial", 18, "bold"), bg="#2b2b2b",
                 fg="#F0D9B5").pack(pady=(10, 4))
        if self.is_hva:
            you = "White" if human == chess.WHITE else "Black"
            tk.Label(side, text=f"You: {you}", font=("Arial", 12), bg="#2b2b2b",
                     fg="white").pack()

        self.status = tk.Label(side, text="", font=("Arial", 13, "bold"), bg="#2b2b2b",
                               fg="#7BD36B", wraplength=230, justify="left")
        self.status.pack(pady=12)

        tk.Label(side, text="Moves", font=("Arial", 11, "bold"), bg="#2b2b2b",
                 fg="white").pack(anchor="w")
        box = tk.Frame(side)
        box.pack()
        sb = tk.Scrollbar(box)
        sb.pack(side="right", fill="y")
        self.moves_txt = tk.Text(box, width=24, height=16, font=("Consolas", 11),
                                 state="disabled", yscrollcommand=sb.set,
                                 bg="#1e1e1e", fg="#dddddd")
        self.moves_txt.pack(side="left")
        sb.config(command=self.moves_txt.yview)

        if not self.is_hva:
            tk.Label(side, text="AI move delay (ms)", bg="#2b2b2b", fg="white",
                     font=("Arial", 10)).pack(pady=(12, 0))
            self.speed = tk.Scale(side, from_=100, to=1500, orient="horizontal",
                                  length=200, bg="#2b2b2b", fg="white",
                                  highlightthickness=0)
            self.speed.set(500)
            self.speed.pack()
            self.pause_btn = tk.Button(side, text="Pause", width=14, font=("Arial", 11),
                                       command=self.toggle_pause)
            self.pause_btn.pack(pady=6)

        tk.Button(side, text="New Game / Menu", width=14, font=("Arial", 11),
                  command=self.show_menu).pack(pady=6)

        self.draw()
        self.next_turn()

    # ------------------------------------------------------------ helpers
    def sq_to_xy(self, sq):
        f, r = chess.square_file(sq), chess.square_rank(sq)
        col, row = (7 - f, r) if self.flip else (f, 7 - r)
        return MARGIN + col * SQ, MARGIN + row * SQ

    def xy_to_sq(self, x, y):
        col, row = (x - MARGIN) // SQ, (y - MARGIN) // SQ
        if not (0 <= col < 8 and 0 <= row < 8):
            return None
        f, r = (7 - col, row) if self.flip else (col, 7 - row)
        return chess.square(f, r)

    def side_name(self, color):
        return "White" if color == chess.WHITE else "Black"

    def is_human_turn(self):
        return self.is_hva and self.board.turn == self.human

    # ------------------------------------------------------------ drawing
    def draw(self):
        c = self.canvas
        c.delete("all")
        b = self.board

        check_sq = b.king(b.turn) if b.is_check() else None

        for sq in chess.SQUARES:
            x, y = self.sq_to_xy(sq)
            color = LIGHT if (chess.square_file(sq) + chess.square_rank(sq)) % 2 == 1 else DARK
            if self.last_move and sq in (self.last_move.from_square, self.last_move.to_square):
                color = C_LAST
            if sq == self.selected:
                color = C_SELECT
            if sq == check_sq:
                color = C_CHECK
            if sq in self.targets:
                color = C_MOVE
            c.create_rectangle(x, y, x + SQ, y + SQ, fill=color, outline="")

            if sq in self.targets:           # dot for quiet move, ring for capture
                cx, cy = x + SQ // 2, y + SQ // 2
                if b.piece_at(sq) or b.is_en_passant(self.targets[sq]):
                    c.create_oval(x + 6, y + 6, x + SQ - 6, y + SQ - 6,
                                  outline=C_DOT, width=5)
                else:
                    c.create_oval(cx - 11, cy - 11, cx + 11, cy + 11,
                                  fill=C_DOT, outline="")

        # coordinates
        for i in range(8):
            f = 7 - i if self.flip else i
            r = i if self.flip else 7 - i
            c.create_text(MARGIN + i * SQ + SQ // 2, MARGIN // 2, text="abcdefgh"[f],
                          fill="#cccccc", font=("Arial", 11, "bold"))
            c.create_text(MARGIN + i * SQ + SQ // 2, MARGIN + BOARD_PX + MARGIN // 2,
                          text="abcdefgh"[f], fill="#cccccc", font=("Arial", 11, "bold"))
            c.create_text(MARGIN // 2, MARGIN + i * SQ + SQ // 2, text=str(r + 1),
                          fill="#cccccc", font=("Arial", 11, "bold"))
            c.create_text(MARGIN + BOARD_PX + MARGIN // 2, MARGIN + i * SQ + SQ // 2,
                          text=str(r + 1), fill="#cccccc", font=("Arial", 11, "bold"))

        # pieces (solid glyphs, white = white fill/black edge, black = black fill/light edge)
        for sq, p in b.piece_map().items():
            x, y = self.sq_to_xy(sq)
            cx, cy = x + SQ // 2, y + SQ // 2 + 2
            fill, edge = ((WHITE_FILL, WHITE_EDGE) if p.color == chess.WHITE
                          else (BLACK_FILL, BLACK_EDGE))
            glyph = SYMBOL[p.piece_type]
            font = (PIECE_FONT, 46)
            for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (-1.5, -1.5),
                           (1.5, -1.5), (-1.5, 1.5), (1.5, 1.5)):
                c.create_text(cx + dx, cy + dy, text=glyph, font=font, fill=edge)
            c.create_text(cx, cy, text=glyph, font=font, fill=fill)

    def set_status(self, text, color="#7BD36B"):
        self.status.config(text=text, fg=color)

    def log_move(self, san, color):
        n = self.board.fullmove_number
        if color == chess.WHITE:
            self.log_line = f"{n:>3}. {san:<8}"
        else:
            if not self.log_line:
                self.log_line = f"{n:>3}. {'...':<8}"
            self.log_line += f" {san}\n"
            self._write_log(self.log_line)
            self.log_line = ""
            return
        self._write_log(self.log_line, partial=True)

    def _write_log(self, line, partial=False):
        t = self.moves_txt
        t.config(state="normal")
        # remove a previously written partial line
        if getattr(self, "_partial", False):
            t.delete("end-1c linestart", "end-1c")
        t.insert("end", line)
        self._partial = partial
        t.see("end")
        t.config(state="disabled")

    # ------------------------------------------------------------ input
    def on_click(self, event):
        if self.game_over or self.thinking or not self.is_human_turn():
            return
        sq = self.xy_to_sq(event.x, event.y)
        if sq is None:
            return

        if self.selected is not None and sq in self.targets:
            self.apply_move(self.targets[sq])
            return

        piece = self.board.piece_at(sq)
        if piece and piece.color == self.human:
            self.selected = sq
            self.targets = {}
            for m in self.board.legal_moves:
                if m.from_square == sq:
                    # keep the queen promotion if several promotions exist
                    if m.to_square not in self.targets or m.promotion == chess.QUEEN:
                        self.targets[m.to_square] = m
        else:
            self.selected, self.targets = None, {}
        self.draw()

    # ------------------------------------------------------------ turns
    def apply_move(self, move):
        san = self.board.san(move)
        color = self.board.turn
        self.log_move(san, color)
        self.board.push(move)
        self.last_move = move
        self.selected, self.targets = None, {}
        self.draw()
        if self.check_end():
            return
        delay = 250 if self.is_hva else self.speed.get()
        self.after_id = self.root.after(delay, self.next_turn)

    def check_end(self):
        outcome = self.board.outcome()
        if outcome is None:
            return False
        self.game_over = True
        if outcome.winner is None:
            reason = outcome.termination.name.replace("_", " ").title()
            msg = f"Draw - {reason}"
        else:
            winner = self.side_name(outcome.winner)
            who = ""
            if self.is_hva:
                who = " (You!)" if outcome.winner == self.human else " (AI)"
            msg = f"CHECKMATE! {winner} wins{who}"
        self.set_status(msg, "#FFD54F")
        self.root.after(300, lambda: messagebox.showinfo("Game Over", msg))
        return True

    def next_turn(self):
        self.after_id = None
        if self.game_over:
            return
        turn = self.side_name(self.board.turn)
        check = "  - CHECK!" if self.board.is_check() else ""

        if self.is_human_turn():
            self.set_status(f"Your turn ({turn}){check}\nClick a piece.")
            return
        if not self.is_hva and self.paused:
            self.set_status("Paused")
            return

        who = "AI" if self.is_hva else f"AI {turn}"
        self.set_status(f"{who} ({turn}) is thinking...{check}", "#FFB74D")
        self.thinking = True
        board_copy = self.board.copy()
        q, depth = self.q, self.depth

        def work():
            q.put(choose_move(board_copy, depth))

        threading.Thread(target=work, daemon=True).start()
        self.poll(self.game_id)

    def poll(self, gid):
        if gid != self.game_id:
            return
        try:
            move = self.q.get_nowait()
        except queue.Empty:
            self.after_id = self.root.after(60, lambda: self.poll(gid))
            return
        self.thinking = False
        self.apply_move(move)

    def toggle_pause(self):
        self.paused = not self.paused
        self.pause_btn.config(text="Resume" if self.paused else "Pause")
        if not self.paused and not self.thinking and not self.game_over:
            self.next_turn()
        elif self.paused:
            self.set_status("Paused", "#FFB74D")


if __name__ == "__main__":
    root = tk.Tk()
    ChessApp(root)
    root.mainloop()