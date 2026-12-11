# Coaching moments (pilot, Nov 29)

`finders.py` holds the finders; `detect.py <rink dir>` runs them on a downloaded rink folder and `coach_app.py` runs them from the page. They scan a game's rink dots (downloaded from /data/games/<id>/rink) for six patterns:
bunching, nobody high in their zone, gap on the rush, empty net front, backcheck (outnumbered), width.
It needs `conf.json` (team sureness per dot from chest brightness: blue chest V < 85, white > 120, hand fixes = sure)
and the period/direction for the game (`our_goal_sign`, Nov 29 hard-coded from the goalie: our net at +x in periods 1 and 3).

Presence checks count only sure-colored players; absence checks treat an unsure dot as possibly ours, so a wrong color
cannot invent a missing defender. Frames where the median skater speed is under 4 ft/s (stoppages, faceoffs) are skipped.

Pilot result: about 30 candidates, 10 held up on video (bunching, net front, width, nobody high). Rush gap and backcheck
did not produce trustworthy moments: rushes are fast, far-side colors are often wrong, and the camera lags on pans.
Moments, rink snapshots and Eric's grades live at /data/games/<id>/coach/ (moments.json, <n>.png, grades.json);
the page is /coach on the games app.

Dec 3 update (Eric's grades: 5 useful, 4 wrong, all 4 were line changes or faceoffs): faceoffs are found as 7+ skaters
standing within 25 ft of a faceoff spot for 2 s. A moment is skipped when it overlaps a faceoff, or when the next faceoff
comes within 20 s with no fast skating in between (the line change before the drop), unless a faceoff ended in the last
15 s (puck just dropped, play live). Each team's player closest to its own net (within 18 ft) is treated as the goalie
and left out of counts. On Nov 29 this removed all 4 wrong reads and kept all 5 useful ones (28 faceoffs found).

Update button (Dec 3): `modal deploy coach/coach_app.py`. The page's "Update moments" spawns `update(game_id)`: it relearns
colors and rebuilds the dots (same as Relearn on the rink page), reruns bunching, net front, width and nobody-high, keeps
every graded moment (flagging the ones the finders no longer see), drops ungraded ones that are gone, and adds up to 6
new ones at least 20 s from any other, with template text marked "New, auto text". Each game needs
`/data/games/<id>/coach/config.json` ({"ours": "b", "breaks": [1020, 2220], "p1_sign": 1} for Nov 29).
Progress is in coach/update.json; the previous moments are saved as moments_before_update.json.
