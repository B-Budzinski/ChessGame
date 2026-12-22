"""Minimal UCI engine for tests: plays the first legal move and logs every command.

Usage: fake_uci_engine.py LOG_FILE [crash | crash-in-game-2 | illegal | no-elo]
"""
import os
import sys

import chess

log_path, mode = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ""
board = chess.Board()
games = 0
with open(log_path, "a", encoding="utf-8", buffering=1) as log:
    log.write(f"pid {os.getpid()}\n")
    for line in sys.stdin:
        command = line.strip()
        log.write(command + "\n")
        if command == "uci":
            print("id name FakeFish")
            if mode != "no-elo":
                print("option name UCI_LimitStrength type check default false")
                print("option name UCI_Elo type spin default 1320 min 1320 max 3190")
            print("uciok")
        elif command == "isready":
            print("readyok")
        elif command == "ucinewgame":
            games += 1
        elif command.startswith("position"):
            setup, _, moves = command.partition(" moves ")
            fen = setup.partition(" fen ")[2]
            board = chess.Board(fen) if fen else chess.Board()
            for uci in moves.split():
                board.push_uci(uci)
        elif command.startswith("go"):
            if mode == "crash" and len(board.move_stack) > 8:
                sys.exit(3)
            if mode == "crash-in-game-2" and games == 2:
                sys.exit(3)
            move = "a1a8" if mode == "illegal" else min(m.uci() for m in board.legal_moves)
            print(f"bestmove {move}")
        elif command == "quit":
            break
        sys.stdout.flush()
