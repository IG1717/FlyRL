To start FlightGear at correct coordinates use: 

```
/Applications/FlightGear.app/Contents/MacOS/FlightGear --fdm=null --native-fdm=socket,in,60,,5550,udp --lat=29.7595 --lon=-95.1638 --enable-terrasync --timeofday=noon --disable-ai-traffic
```

To run flight path run:

```
uv run test_jbsim.py
```