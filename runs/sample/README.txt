Run folder saved automatically by run_sim.py.

Load it in Python (from the repo root):
    from slam.dataset import load_run
    run = load_run("runs/sample")

Files
  data.npz            every number from the run (see the list in slam/dataset.py)
  summary.json        RMSE / final error of odometry (and SLAM once the optimizer works), graph stats, settings
  replay.json         replay exactly:  python run_sim.py --replay runs/sample
  graph_odom.g2o      pose graph as the robot built it (odometry guess + any loop closures it made)
  graph_oracle.g2o    odometry edges + ground-truth loop closures with noise (ready to test an optimizer)
  graph_true.g2o      same edges as graph_odom, nodes at the TRUE poses (the answer key)
  graph_est.g2o       nodes at the current SLAM estimate
  loop_attempts.json  every loop-closure attempt with inputs, outputs and the true answer
  final.png           last frame of the window (window runs only)
