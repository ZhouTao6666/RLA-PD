"""Approximate dispatch-time alternatives from a previous RR requests.csv."""
import csv
import sys
from pathlib import Path

def estimate(rows):
    for x in rows:
        t = float(x['sent'])
        p, d = [0]*3, [0]*5
        for y in rows:
            start = float(y['sent'])
            if start >= t:
                continue
            if start + float(y['p_response_ms'])/1000 > t:
                p[int(y['p'])] += int(y['input'])
            if float(y['last']) > t:
                d[int(y['d'])-3] += 1
        dest = int(x['d'])-3
        yield p[int(x['p'])]>min(p), d[dest]>min(d), d[dest]>=8 and min(d)<8

if __name__ == '__main__':
    with Path(sys.argv[1]).open() as f:
        data = list(csv.DictReader(f))
    w = csv.writer(sys.stdout)
    w.writerow(['stage','n','p_nonmin','d_nonmin','d_ge8_with_alternative_lt8'])
    for name in dict.fromkeys(x['stage'] for x in data):
        rows = [x for x in data if x['stage']==name]
        w.writerow([name,len(rows),*map(sum,zip(*estimate(rows)))])
