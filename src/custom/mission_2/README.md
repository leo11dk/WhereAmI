# Mission 2

Input: `(2, {"color": "blue"})`. Valid colors are blue, green and orange.

From the current pose, navigate to the cone room, align with the doorway and search the RGB-D frames for the requested color. Stop 0.75 m from the estimated cone center on the door side. After a respawn, discard old frames and wait for a fresh localization session. A blocked route can still fail.

Keep the common navigation package, bringup launch file and sensor walker together. Rebuild the ROS packages after changing source files. The cone exit stages also apply when the next mission requests a corridor goal directly. No special exit is assumed for the cliff course.

Run `python tools/check_walk_routes.py` from the repository root on the combined submission. It reports which missions still inherit the default velocity publisher. Check actual joint-command gaps and the built-in walker's idle state during the recorded run. Practice benchmarks and the Fast DDS profile are optional and do not configure the official run.
