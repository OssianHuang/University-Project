import pandas as pd
import dask.dataframe as dd

from dask.diagnostics import ProgressBar

pbar = ProgressBar()
pbar.register()  # 註冊進度條


def vd_convert_1to2(path_vd1, path_vd2):
    ddf = dd.read_parquet(path_vd1, engine='pyarrow')

    # 轉換str為datetime格式
    ddf['DataCollectTime'] = dd.to_datetime(
        ddf['DataCollectTime'],
        format='%Y-%m-%dT%H:%M:%S%z'
    )
    # 去除時區
    ddf['DataCollectTime'] = ddf['DataCollectTime'].dt.tz_localize(None)

    # 篩選日期、欄位
    (
        ddf[(ddf['DataCollectTime'] >= '2024-01-01 00:00:00')
            & (ddf['DataCollectTime'] <= '2024-12-31 23:59:59')]
        .loc[:, ['VDID', 'DataCollectTime', 'LaneID', 'Speed', 
                 'Occupancy', 'VehicleType', 'Volume', 'VehicleSpeed']]
        .to_parquet(path_vd2)
    )


# usage example
# vd_convert_1to2(r"F:\merged_VD_all.parquet", r"F:\vd_pre.parquet")
