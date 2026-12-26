// External benchmark adapter. Compile alongside DavidNHill/Minesweeper.
// No external source or compiled dependency is distributed with Mineswift.
import java.io.*;
import java.util.*;
import java.util.concurrent.*;
import minesweeper.gamestate.GameStateReader;
import minesweeper.gamestate.GameStateModel;
import minesweeper.solver.Solver;
import minesweeper.solver.ThreadManager;
import minesweeper.solver.settings.PlayStyle;
import minesweeper.solver.settings.SettingsFactory;
import minesweeper.solver.settings.SettingsFactory.Setting;
import minesweeper.solver.utility.BinomialCache;
import minesweeper.structure.Action;
import minesweeper.structure.Location;

public final class HillReplay {
    private static final ThreadLocal<BinomialCache> CACHE = ThreadLocal.withInitial(
        () -> new BinomialCache(5000, Solver.BINOMIAL_CACHE_LIMIT, Solver.binomialEngine));

    private static String play(String line, Setting preset) throws Exception {
        var f = line.split(",");
        int width = Integer.parseInt(f[1]);
        int height = Integer.parseInt(f[2]);
        int first = Integer.parseInt(f[3]);
        var mines = new ArrayList<Location>();
        for (int j = 4; j < f.length; ++j) {
            int id = Integer.parseInt(f[j]);
            mines.add(new Location(id % width, id / width));
        }
        var board = GameStateReader.loadMines(width, height, mines, Collections.emptyList());
        if (!board.doAction(new Action(first % width, first / width, Action.CLEAR))
            || board.getGameState() == GameStateModel.LOST)
            throw new IllegalArgumentException("invalid start " + f[0]);
        var settings = SettingsFactory.GetSettings(preset).setSingleThread(true);
        var player = new Solver(board, settings, false);
        player.setPlayStyle(PlayStyle.NO_FLAG);
        player.setBinomialCache(CACHE.get());
        int guesses = 0;
        String result = "win";
        var trace = new StringBuilder();
        for (int turns = 0; board.getGameState() == GameStateModel.STARTED; ++turns) {
            if (turns >= width * height) throw new IllegalStateException("loop " + f[0]);
            player.start();
            Action[] moves = player.getResult();
            if (moves.length == 0) throw new IllegalStateException("stalled " + f[0]);
            for (var move : moves) {
                if (move.getAction() != Action.CLEAR)
                    throw new IllegalStateException("unexpected non-open " + f[0]);
                if (board.doAction(move)) {
                    if (!move.isCertainty()) guesses++;
                    trace.append(' ').append(move.y * width + move.x);
                }
                if (board.getGameState() == GameStateModel.LOST) {
                    result = move.isCertainty() ? "logic" : "guess";
                    break;
                }
                if (board.getGameState() == GameStateModel.WON) break;
            }
        }
        return f[0] + "," + result + "," + guesses + "," + first + trace.toString();
    }

    public static void main(String[] args) throws Exception {
        int jobs = Integer.parseInt(args[2]);
        Setting preset = Setting.valueOf(args[3]);
        var pool = Executors.newFixedThreadPool(jobs);
        try (var in = new BufferedReader(new FileReader(args[0]));
             var out = new BufferedWriter(new FileWriter(args[1]))) {
            int done = 0;
            long start = System.nanoTime();
            for (;;) {
                var work = new ArrayList<Future<String>>();
                for (int i = 0; i < 1024; ++i) {
                    String line = in.readLine();
                    if (line == null) break;
                    work.add(pool.submit(() -> play(line, preset)));
                }
                if (work.isEmpty()) break;
                for (var item : work) {
                    out.write(item.get());
                    out.newLine();
                }
                out.flush();
                done += work.size();
                System.err.printf(Locale.ROOT, "%d games in %.1fs%n", done, (System.nanoTime()-start)/1e9);
            }
        } finally {
            pool.shutdown();
            pool.awaitTermination(1, TimeUnit.HOURS);
            ThreadManager.shutdown();
        }
    }
}
