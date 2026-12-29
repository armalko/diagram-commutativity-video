"""Typeset the working manuscript and add the project series design with ReportLab."""
from pathlib import Path
from io import BytesIO
import argparse
import subprocess
from pypdf import PdfReader, PdfWriter
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT=Path(__file__).resolve().parents[1]
stem='All_source_path_losses'
tmp=ROOT/'tmp/pdfs/math'
final=ROOT/'output/pdf'
tmp.mkdir(parents=True,exist_ok=True)
final.mkdir(parents=True,exist_ok=True)
parser=argparse.ArgumentParser()
parser.add_argument('--cached',action='store_true',help='Only use cached TeX packages')
args=parser.parse_args()
source=ROOT/'paper'/(stem+'.tex')
subprocess.run(['tectonic','--untrusted',*(['-C'] if args.cached else []),
                '--keep-logs','-o',str(tmp),str(source)],check=True)
log=(tmp/(stem+'.log')).read_text()
if 'Overfull' in log or 'undefined references' in log:
    print('Inspect the TeX log for unresolved references or overflow.')
reader=PdfReader(tmp/(stem+'.pdf'))
out=PdfWriter(clone_from=reader)
try:
    import matplotlib
    fontdir=Path(matplotlib.get_data_path())/'fonts/ttf'
except ImportError:
    fontdir=next((ROOT/'.venv').glob('lib/python*/site-packages/matplotlib/mpl-data/fonts/ttf'))
for name,basename in [('Series','DejaVuSans'),('SeriesBold','DejaVuSans-Bold')]:
    pdfmetrics.registerFont(TTFont(name,str(fontdir/(basename+'.ttf'))))
for i,page in enumerate(out.pages,1):
    w,h=map(float,(page.mediabox.width,page.mediabox.height))
    margin=68
    overlay=BytesIO()
    c=Canvas(overlay,pagesize=(w,h))
    c.setFont('SeriesBold',8.2)
    c.setFillColor(HexColor('#007569'))
    c.drawString(margin,h-36,'ALGORITHMS FOR PATH CONSISTENCY')
    c.setFillColor(HexColor('#52697B'))
    c.drawRightString(w-margin,h-36,'WORKING DRAFT')
    c.setStrokeColor(HexColor('#C9D6DC'))
    c.setLineWidth(.55)
    c.line(margin,h-46,w-margin,h-46)
    c.line(margin,47,w-margin,47)
    c.setFont('Series',8.4)
    c.drawString(margin,30,'All-source path losses on ordered DAGs')
    c.setFont('SeriesBold',8.2)
    c.drawRightString(w-margin,30,f'MATHEMATICAL NOTE    /    {i:02d}')
    c.showPage()
    c.save()
    overlay.seek(0)
    page.merge_page(PdfReader(overlay).pages[0])
out.add_metadata({'/Title':'Evaluating all-source path losses on ordered directed acyclic graphs',
                  '/Author':'Research working draft','/Subject':'Exact evaluation, gradients and branch votes'})
out.write(final/(stem+'.pdf'))
print('Wrote',len(out.pages),'pages')
