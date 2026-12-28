"""Fetch official NOAA MRMS radar-only products, crop and symbolize (no accumulation math)."""
import datetime as dt, gzip, io, json, re, os, tempfile
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from PIL import Image
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_bounds
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'; OUT=DATA/'frames'; OUT.mkdir(parents=True,exist_ok=True)
BASE='https://noaa-mrms-pds.s3.amazonaws.com/'
MASK=np.asarray(Image.open(ROOT/'watershed-mask.png').convert('L'))>127
BOUNDS=(-72,41.25,-71.4,41.75); W,H=720,600
UTC=dt.timezone.utc

def get_frame(t,h):
    date=t.strftime('%Y%m%d'); stamp=t.strftime('%Y%m%d-%H%M%S'); prod=f'RadarOnly_QPE_{h:02d}H_00.00'
    key=f'CONUS/{prod}/{date}/MRMS_{prod}_{stamp}.grib2.gz'
    name=f'qpe_{h:02d}h_{stamp}.png'; dest=OUT/name
    if not dest.exists():
        with urlopen(BASE+key,timeout=45) as response: raw=gzip.decompress(response.read())
        with rasterio.MemoryFile(raw) as mem, mem.open() as src:
            if src.count!=1 or not src.crs: raise ValueError('Unexpected GRIB grid')
            tags=src.tags(1)
            if tags.get('GRIB_UNIT') not in ('[mm]','mm'): raise ValueError(f'Unexpected unit: {tags}')
            valid=int(tags['GRIB_VALID_TIME'].split()[0]); assert valid==int(t.timestamp()), 'Timestamp mismatch'
            values=np.full((H,W),np.nan,dtype='float32')
            reproject(rasterio.band(src,1),values,src_transform=src.transform,src_crs=src.crs,src_nodata=src.nodata,dst_transform=from_bounds(*BOUNDS,W,H),dst_crs='EPSG:4326',dst_nodata=np.nan,resampling=Resampling.nearest)
        rgba=np.zeros((H,W,4),dtype=np.uint8)
        # Missing/negative values are visibly gray; zero is transparent.
        rgba[MASK & (~np.isfinite(values)|(values<0))]=[140,140,140,200]
        inches=values/25.4
        for lower,color in [(0,[100,215,255,185]),(.01,[41,144,238,215]),(.05,[0,197,155,225]),(.10,[54,206,54,225]),(.25,[255,218,36,225]),(.50,[255,125,30,225]),(1,[217,36,100,225])]:
            rgba[MASK & (inches>0) & (inches>=lower)]=color
        tmp=dest.with_suffix('.tmp'); Image.fromarray(rgba).save(tmp,format='PNG');tmp.replace(dest)
    return {'t':int(t.timestamp()*1000),'hours':h,'path':'frames/'+name,'source':BASE+key}

def main():
    now=dt.datetime.now(UTC).replace(minute=0,second=0,microsecond=0)
    frames=[]
    for i in range(74):
        t=now-dt.timedelta(hours=i)
        try: frames.append(get_frame(t,3))
        except Exception as e: print(t, type(e).__name__, str(e)[:160],flush=True)
    if not frames: raise RuntimeError('No verified NOAA frames; preserve prior manifest')
    frames=sorted(frames,key=lambda f:f['t']); end=frames[-1]['t'];frames=[f for f in frames if f['t']>end-72*3600000]
    totals={}
    for h in (24,48,72):
        try: totals[str(h)]=get_frame(dt.datetime.fromtimestamp(end/1000,UTC),h)
        except Exception as e: print('Total unavailable',h,e)
    manifest={'version':1,'end':end,'frames':frames,'totals':totals,'source':'NOAA MRMS RadarOnly QPE via NOAA Open Data AWS'}
    tmp=DATA/'manifest.tmp';tmp.write_text(json.dumps(manifest,indent=2));tmp.replace(DATA/'manifest.json')
    keep={f['path'] for f in frames+list(totals.values())}
    for f in OUT.glob('qpe_*.png'):
        if 'frames/'+f.name not in keep:f.unlink()
if __name__=='__main__':main()
