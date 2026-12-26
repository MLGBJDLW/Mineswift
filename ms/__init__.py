"""Mineswift reads visible Minesweeper boards and plays them.

The solver proves safe moves from the public Board. FrontierPolicy uses the
learned model and native search when an uncertain choice remains. The
interactive entry points are ms.app and ms.play_web. The offline simulator
in ms.engine alone holds the mine layout during a paired evaluation.
"""

__version__ = "0.5.0"
