To start FlightGear at correct coordinates use: 

```
/Applications/FlightGear.app/Contents/MacOS/FlightGear --fdm=null --native-fdm=socket,in,60,,5550,udp --lat=29.7595 --lon=-95.1638 --enable-terrasync --timeofday=noon --disable-ai-traffic
```

To fly the plane from Python controls:

```
uv run src/demo_jbsim_python_control.py
```

To play JSBSim's built-in C172 flight script:

```
uv run src/demo_jbsim_planned_path.py
```

## Layout

- `envs/`: Gymnasium environments (`from envs import FlightEnv`)
- `src/`: scripts to run
- `config/`: FlightGear connection settings
- `runs/`: training output (not in git)
