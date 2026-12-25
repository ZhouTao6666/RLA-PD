from pathlib import Path
import json,csv,sys
root=Path(sys.argv[1])
data=dict(rows=list(csv.DictReader((root/'ranking.csv').open())),hw=json.loads((root/'hardware.json').read_text()),cal=list(csv.DictReader((root/'calibration.csv').open())))
template=Path(__file__).with_name('report.html').read_text()
(root/'Qwen3-8B.html').write_text(template.replace('__PAYLOAD__',json.dumps(data,ensure_ascii=False).replace('<','\\u003c')))
