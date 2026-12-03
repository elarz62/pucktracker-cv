"""Run the coaching finders on a downloaded rink folder: python detect.py <rink dir> (needs dots.json, torso.json,
team_fix.json there and coach config below). Writes episodes.json and faceoffs.json here."""
import glob, json, sys
from finders import load_rows, find, sureness

RD = sys.argv[1] if len(sys.argv) > 1 else '../c29/rink'
CFG = {"breaks": [1020, 2220], "p1_sign": 1}   # Nov 29: our net at +x in periods 1 and 3
df, cams = load_rows(json.load(open(f)) for f in glob.glob(RD + '/[0-9]*.json'))
team = df.groupby('dot').team.agg(lambda s: s.mode()[0]).to_dict()
conf = sureness(json.load(open(RD + '/dots.json')), json.load(open(RD + '/torso.json')), json.load(open(RD + '/team_fix.json')), team)
res, fos = find(df, cams, conf, CFG)
json.dump(res, open('episodes.json', 'w'))
json.dump(fos, open('faceoffs.json', 'w'))
for k, v in res.items():
    print(k, len(v), 'episodes;', 'total', round(sum(e['dur'] for e in v)), 's')
