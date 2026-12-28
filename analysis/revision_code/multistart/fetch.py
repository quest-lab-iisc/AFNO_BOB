from requests.exceptions import HTTPError
import cdsapi, os, time, datetime
from data_pipeline.download_tigge import VARIABLES, MEMBERS, LEADTIME_HOURS, AREA
from pathlib import Path
import eccodes as ec

root = Path(__file__).resolve().parent / "raw"
c = cdsapi.Client(
    timeout=90, retry_max=3, sleep_max=30, progress=False, quiet=True
).client
months = ["01", "04", "06", "10"]


def split(f, dates):
    files = {d: open(root / (d + ".part"), "wb") for d in dates}
    try:
        with open(f, "rb") as inp:
            while (g := ec.codes_grib_new_from_file(inp)) is not None:
                ec.codes_write(g, files[str(ec.codes_get(g, "dataDate"))])
                ec.codes_release(g)
    finally:
        for h in files.values():
            h.close()
    for d in dates:
        tmp = root / (d + ".part")
        with open(tmp, "rb") as h:
            assert ec.codes_count_in_file(h) == 2700, d
        tmp.replace(root / (d + ".grib"))
    f.unlink()


while True:
    pending = 0
    for year in ("2021", "2022", "2023", "2024"):
        groups = [["01"], months[1:]] if year == "2021" else [months]
        for group in groups:
            dates = [year + m + "14" for m in group]
            if all((root / (d + ".grib")).exists() for d in dates):
                continue
            key = dates[0] if len(group) == 1 else year + "batch"
            path = root / (key + ".id")
            if not path.exists():
                if pending >= 5:
                    continue
                req = dict(
                    origin="ecmwf",
                    year=year,
                    month=group,
                    day=["14"],
                    time="00:00",
                    level_type="single_level",
                    variable=VARIABLES,
                    forecast_type="perturbed_forecast",
                    number=MEMBERS,
                    leadtime_hour=LEADTIME_HOURS,
                    data_format="grib",
                    area=AREA,
                )
                job = c.submit("tigge-forecasts", req)
                path.write_text(job.request_id)
            job = c.get_remote(path.read_text().strip())
            status = job.status
            print(datetime.datetime.now(), key, status)
            if status == "successful":
                f = root / (key + ".tmp")
                try:
                    job.download(str(f))
                except HTTPError as exc:
                    if (
                        exc.response is None
                        or exc.response.status_code != 404
                        or "results expired" not in str(exc).lower()
                    ):
                        raise
                    path.rename(root / (key + "." + job.request_id + ".expired"))
                    print(key, "expired, re-requesting")
                    req = dict(
                        origin="ecmwf",
                        year=year,
                        month=group,
                        day=["14"],
                        time="00:00",
                        level_type="single_level",
                        variable=VARIABLES,
                        forecast_type="perturbed_forecast",
                        number=MEMBERS,
                        leadtime_hour=LEADTIME_HOURS,
                        data_format="grib",
                        area=AREA,
                    )
                    job = c.submit("tigge-forecasts", req)
                    path.write_text(job.request_id)
                    print(key, job.status)
                    pending += 1
                    continue
                split(f, dates)
                print("downloaded", dates)
            elif status in ("failed", "dismissed", "rejected", "deleted"):
                raise RuntimeError((key, status, job.request_id))
            else:
                pending += 1
    if not pending:
        break
    time.sleep(45)
