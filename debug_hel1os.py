import numpy as np
from astropy.io import fits
import glob, os

data_dir = r"C:\Project\Solar flare detection pipeline\data"
files = glob.glob(os.path.join(data_dir, "hel1os_*.fits"))
print(f"Found files: {files}")

for fpath in files:
    print(f"\n=== {os.path.basename(fpath)} ===")
    with fits.open(fpath) as hdul:
        hdul.info()
        for hdu in hdul[1:]:
            try:
                isot = hdu.data["ISOT"]
                if hasattr(isot[0], 'decode'):
                    isot = np.array([s.decode('utf-8').strip() for s in isot])
                print(f"  HDU {hdu.name}: first={isot[0]!r}, last={isot[-1]!r}, count={len(isot)}")
            except Exception as e:
                print(f"  HDU {hdu.name}: error={e}")
