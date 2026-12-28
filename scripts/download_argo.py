"""Fetch the four observation windows used in Figures 12–15."""

from datetime import date, timedelta
from pathlib import Path
from urllib.request import urlretrieve


def main():
    for month in [1, 4, 6, 10]:
        start = date(2020, month, 14)
        folder = Path("data/argo") / start.strftime("%b%Y").lower()
        folder.mkdir(exist_ok=True, parents=True)
        for lead in range(10):
            day = start + timedelta(days=lead)
            path = folder / day.strftime("%Y%m%d_prof.nc")
            if not path.exists():
                url = (
                    "https://www.ncei.noaa.gov/data/oceans/argo/gadr/data/indian/"
                    + day.strftime("%Y/%m/%Y%m%d_prof.nc")
                )
                urlretrieve(url, path.with_suffix(".part"))
                path.with_suffix(".part").replace(path)


if __name__ == "__main__":
    main()
