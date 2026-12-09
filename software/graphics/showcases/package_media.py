from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json,html
R=Path(__file__).resolve().parents[1];W=R.parent;M=R/'media';F=W/'report-draft/figures'
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',26)
def montage(name,panels,cols=2):
 rows=(len(panels)+cols-1)//cols;sheet=Image.new('RGB',(640*cols,435*rows),'white');draw=ImageDraw.Draw(sheet)
 for i,(case,style,time,label) in enumerate(panels):
  if case.startswith('representation-'):
   im=Image.open(M/case/f'{style}.gif');im.seek(6);im=im.convert('RGB')
  else:im=Image.open(M/case/f'{style}-{time}.png').convert('RGB')
  im=im.crop((0,0,640,435));d=ImageDraw.Draw(im);d.rectangle((0,0,640,55),fill='#f2f7fc');d.text((14,12),label,font=font,fill='#172f49');sheet.paste(im,(i%cols*640,i//cols*435))
 sheet.save(F/f'showcase-{name}.png')
montage('sampling',[(f'representation-{n}',style,'initial',f'{n} particles | {style}') for style in ('points','surface') for n in (64,512,1728)],3)
montage('rotation',[(f'rotation-{m}','surface','final',f'{m} | 0.300 s') for m in ('PIC','FLIP','blend05','APIC')])
montage('release',[('release-APIC',style,t,label) for style in ('points','surface') for t,label in [('initial','Initial stretch | '+style),('final','After 40 ms | '+style)]])
montage('viscosity',[(f'viscosity-{v}','surface','final',f'Viscosity {v} Pa s | 1.000 s') for v in (0,5,50,200)])
montage('interaction',[(case,style,'final',label+' | '+style) for case,label in [('wall-oblique','Floor impact'),('liquid-solid','Liquid and solid')] for style in ('points','surface')])
montage('heat',[(case,'surface',time,label) for case,kind in [('two-particle-pair','Two particles'),('slab-pair','Slab')] for time,label in [('initial',kind+' | initial'),('final',kind+' | final')]])
montage('melting',[(f'melting-{case}-{variant}','surface','final',f'{variant} | '+('2.0 s, heat only' if case=='front' else '2.2 s, released')) for case in ('front','release') for variant in ('grid','pair')])
records=[];cards=[]
for d in sorted(M.iterdir()):
 if not d.is_dir():continue
 meta=json.loads((d/'manifest.json').read_text());sizes={}
 for style in ('points','surface'):
  with Image.open(d/f'{style}.gif') as im:
   assert im.n_frames>1;assert im.size==(640,460);sizes[style]=dict(frames=im.n_frames,bytes=(d/f'{style}.gif').stat().st_size)
 records.append(dict(case=d.name,**sizes));title=html.escape(d.name.replace('-',' '));cards.append(f'<section><h2>{title}</h2><div class="pair"><figure><img loading="lazy" src="media/{d.name}/points.gif"><figcaption>Particle view</figcaption></figure><figure><img loading="lazy" src="media/{d.name}/surface.gif"><figcaption>Display surface</figcaption></figure></div></section>')
(R/'media-audit.json').write_text(json.dumps(records,indent=2))
page='''<!doctype html><html><head><meta charset="utf-8"><title>MPM showcase</title><style>body{margin:35px auto;max-width:1300px;font:17px Arial;background:#f5f7fa;color:#18314a}h1{font-size:34px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px}figure{margin:0}img{width:100%;border-radius:10px}section{background:white;padding:20px;margin:28px 0;border-radius:12px}figcaption{padding:8px}p{max-width:1000px;line-height:1.5}@media(max-width:800px){.pair{grid-template-columns:1fr}}</style></head><body><h1>MPM behaviour showcase</h1><p>Each pair uses the same saved simulation states. Time labels show physical simulation time; GIF playback is slowed for readability. Sampling examples are static states with an orbiting camera. Filled surfaces are display reconstructions, not the solver's collision or pressure surface. No new simulation is needed to view these files.</p><p>New runs: full mechanical rotation and release under PIC, FLIP, 5% PIC blend and APIC; liquid viscosity at 0, 5, 50 and 200 Pa s. Other scenes reuse the completed component runs. All parameter values are demonstration settings, not calibrated substance identities.</p>'''+''.join(cards)+'</body></html>'
(R/'index.html').write_text(page,encoding='utf-8');print('Packaged',len(records),'cases,',2*len(records),'GIFs')
# Small contact sheet for reviewing every point and surface output.
thumb=Image.new('RGB',(1200,((len(records)+3)//4)*370),'white');draw=ImageDraw.Draw(thumb)
for i,record in enumerate(records):
 d=M/record['case'];x=i%4*300;y=i//4*370;draw.text((x+4,y+3),record['case'],fill='black')
 for k,style in enumerate(('points','surface')):
  im=Image.open(d/f'{style}-final.png');im.thumbnail((295,165));thumb.paste(im,(x,y+25+k*170))
thumb.save(R/'derived/media-contact-sheet.png')
