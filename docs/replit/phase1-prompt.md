# PuckTracker hosted app, phase 1: shell, sign-in, Modal proxy

**Scope: development only. Do not publish or deploy, do not activate anything for other users, and do not write to the Modal data.** Build in the Replit workspace, run it in the Replit preview, and report.

Read `docs/replit/README.md` first. It explains the split: Modal holds all the data, models and processing; this app is the front door.

## Decisions already made

- Code lives in a new folder `app/` at the repo root. Nothing outside `app/` changes, except that you write your report to `docs/replit/phase1-report.md`.
- Stack: Node 20 + TypeScript + Express for the server. A small React + Vite + Tailwind front end for the home page only. No other pages are rewritten in this phase.
- Data source: the Modal HTTP API at `process.env.MODAL_API_BASE`. Every request to it carries the header `X-PT-Key: <process.env.MODAL_API_KEY>`. Both values are Replit Secrets and already set. The key never reaches the browser: not in HTML, JS, logs or error messages.
- No video, image or JSON data is copied, cached on disk or stored on Replit. Everything streams through.
- The three existing pages are served unchanged from the repo: `web/rink.html` at `/rink`, `web/coach.html` at `/coach`, `web/sort.html` at `/sort`. Read them from `../web/` at request time, so later fixes to those files show up after a git pull. Do not copy them into `app/`.
- Sign-in: Replit Auth. Access is limited to the emails in the `ALLOWED_EMAILS` secret (comma-separated). Every route, including `/api/*`, `/video/*` and the three pages, requires a signed-in allowed user. A user who is not allowed sees a plain "Not invited" page.
- Users and sessions may use Replit's database, if Replit Auth needs one. No other tables.
- The shift-marking feature is out: the Modal page at `/` (marker) and the endpoints only it uses are not exposed.

## 1. Proxy to Modal

Forward these paths to `MODAL_API_BASE` with the same method, path, query string and body, adding `X-PT-Key`. Return Modal's status, headers and body as-is.

Allowed (anything else under `/api` or `/video` returns 404 without calling Modal):

```
GET  /api/games
GET  /api/rinks
GET  /api/games/:id/status
GET  /api/games/:id/training
GET  /api/games/:id/rink/dotfix
GET  /api/games/:id/rink/:name            (meta, learn, or a minute number)
POST /api/games/:id/rink/teamfix
POST /api/games/:id/rink/relearn
GET  /api/games/:id/sort/pool
GET  /api/games/:id/sort/img/:name
POST /api/games/:id/sort/label
POST /api/games/:id/sort/retrain
GET  /api/coach/games
GET  /api/games/:id/coach
GET  /api/games/:id/coach/img/:n.png
GET  /api/games/:id/coach/update
POST /api/games/:id/coach/update
POST /api/games/:id/coach/grade
POST /api/upload/start
GET  /api/upload/:uid
PUT  /api/upload/:uid                     (16 MB chunk bodies)
POST /api/upload/:uid/finish
POST /api/games/new
GET  /video/:id/master.mp4
```

Requirements, each of which the pages depend on:
- **Video:** pass the browser's `Range` header through. Return `206` with `Content-Range`, `Content-Length` and `Accept-Ranges` intact. Stream the body; never buffer a whole response, since a game video is about 600 MB. If the browser disconnects, abort the upstream request.
- **Compression:** minute files come back gzip-compressed (`Content-Encoding: gzip`). Pass the bytes and header through unchanged. Do not decompress, and do not add your own compression on top.
- **Uploads:** `PUT /api/upload/:uid` carries 16 MB raw bodies. Stream them upstream without a body-size limit below 20 MB.
- **Caching headers** from Modal (`Cache-Control`, `Vary`) pass through unchanged.

Build it, then report.

## 2. Pages and home

- `/rink`, `/coach`, `/sort`: serve the files from `../web/` as described above.
- `/` is a simple home page in the React front end. It shows:
  - a list of games from `GET /api/games`, each linking to `/rink?game=<id>`, `/coach?game=<id>` and `/sort?game=<id>`;
  - a sign-out link.
  - Show only what the API returns. Do not invent counts, statuses or stats.
- Before building the list, look at the JSON `/api/games` actually returns and describe its fields in the report.

Build it, then report.

## 3. Measurements (report numbers, not conclusions)

Run these in the preview with a signed-in session. Report what actually happened, including failures. The expectations below are guesses, so report it if they're wrong.

1. Time for the first byte and total time of `GET /video/2026-12-05/master.mp4` with `Range: bytes=300000000-308388607`, through the app. Then the same request straight to Modal from the Replit server, with the key. The expectation is that the app adds under 0.5 s. Report both numbers.
2. `GET /api/games/2026-12-05/rink/20?b=<meta.built>` with `Accept-Encoding: gzip`. Report the bytes on the wire and the `Content-Encoding` header the browser received. Expected: about 145 KB, gzip.
3. Open `/rink?game=2026-12-05` in the preview. Play, scrub, and toggle "Boxes on video". Report any console errors, and whether dots move with the video.
4. Find Replit's outbound data (egress) pricing for this account's plan. Estimate the cost of one person watching one full game, at about 600 MB.

Do **not** test any `POST` or `PUT` route. Each one writes training labels, starts a rebuild or a retrain, or uploads a game. Eric tests those by hand. If a test seems to need one, stop and say so.

## Non-goals (must not change)

- Anything outside `app/`, except the report file. That includes `web/*.html`, `games_app.py`, `ingest_app.py`, everything in `overlay/`, `coach/` and `pucktracker/`, `configs/`, and `games/*.json`.
- No Modal deploys, Modal CLI use, or changes to Modal secrets, volumes or apps.
- No rewrite, restyle or "cleanup" of rink.html, coach.html or sort.html, even if they look improvable. Write suggestions in the report instead.
- No mock data, placeholder stats or sample games.
- No storage of videos, images, labels or Modal responses on Replit.
- No new Modal endpoints, and no calls to endpoints outside the allowed list.
- No publish or deploy of the Replit app.

Where a requirement here conflicts with something you find (a header the pages need that is not listed, an endpoint the pages call that is missing, a Replit limit on body size or streaming), **report the conflict rather than working around it**.

## Build order and stops

1. Section 1 (proxy). Then check that `GET /api/games` works through the proxy.
2. Section 2 (pages and home).
3. Section 3 (measurements).
4. **Stop.** Write `docs/replit/phase1-report.md` with:
   - what was built (files, routes);
   - the `/api/games` field list;
   - every measurement, with raw numbers;
   - console errors seen;
   - anything you could not do, and why;
   - suggestions, kept separate from what you did.

Do not start phase 2.
