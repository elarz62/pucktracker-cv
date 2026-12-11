# Hosted app on Replit: how it fits with Modal

Written 2026-12-09 for moving the rink view and coaching pages into a full hosted app built on Replit.

## The split

**Modal stays the engine and the data store. Replit becomes the app people open.**

Everything that took weeks to build and train lives on Modal and stays there, untouched:

| On Modal (volume `pucktracker-videos`, apps `pucktracker-*`) | What it is |
|---|---|
| `videos/`, `games/<id>/master.mp4` | Uploaded LiveBarn files and the joined game videos |
| `out/<stem>/tracks.csv`, `teams.csv` (+ `*_before_teamcut.csv`) | Player tracks, with the team re-check applied |
| `models/team_white.pt`, `models/team_blue.pt` | The trained team models (ours / them / ref / not a player / goalie) |
| `games/<id>/sort/labels.json`, `rink/team_fix.json`, `rink/goalie_fix.json`, `tags.json` | Every hand label: sorts, click fixes, goalie fixes, jersey tags. This is the training data. |
| `games/<id>/rink/*` | Rink dots per minute, camera fit, goalie spans, meta |
| `games/<id>/coach/*` | Coaching moments, snapshots, grades |
| `overlay/refs/<rink>/rink.json` + `rinks.json` (in this repo, deployed with the rink app) | Camera calibration per rink |
| Apps: ingest, retrack, teammodel, rink, coach, games | Tracking, re-check, training, rink build, coaching finders, and the HTTP API |

Replit owns: sign-in, users, the page shell and navigation, and (later) rewritten pages. Its server calls
the Modal HTTP API (`games_app.py`, app `pucktracker-games`) with a server-only key, and passes video and
data through to the browser. The browser never talks to Modal directly and never sees the key.

Training keeps working because sorting, click fixes, Retrain and Update moments are all Modal API calls:
the Replit app only forwards them.

## One-time setup (Eric)

1. Merge the pull request that brings this branch into `main`, then point Replit at the repo's `main` branch.
2. Make one long random key (a password manager can generate it; 40+ characters).
3. Modal dashboard > Secrets > Create: name `pucktracker-api`, key `API_KEY`, value = that key.
   Then tell Claude, which attaches the secret to the `pucktracker-games` app and redeploys (one line in `games_app.py`).
4. Replit > Secrets: `MODAL_API_BASE` = `https://elarz62--pucktracker-games-web.modal.run`, `MODAL_API_KEY` = the same key.

The old links (`/rink?k=...`) keep working on Modal the whole time, as a fallback.

## What is not in the app yet (Modal side, Claude's work)

- **New rink camera setup.** A new rink still needs a one-time camera calibration that Claude runs by hand
  (see `overlay/calib_rink.py`). Until a "Set up camera" screen exists, a game at a new rink shows
  "New rink: the camera needs a one-time setup" and its rink view waits for that step.
- **Coaching setup per game** (period breaks, which net is ours) is written by hand today; it can be worked out
  from where our goalie stands and added to the upload pipeline.

## Phases

1. Shell, sign-in, Modal proxy, existing pages served unchanged (prompt: `phase1-prompt.md`).
2. Phone layout and rewrite of the rink page in the app's design system (after phase 1 is checked).
3. Coaching and sorting pages rewritten; invited users and roles, if wanted.
