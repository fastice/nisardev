import numpy as np
import pyproj
import pytest
import rasterio
from rasterio.transform import from_origin

import nisardev as nisar

SPEEDS = [205., 505., 805.]
DATES = [('2020-01-01', '2020-01-31'), ('2020-02-01', '2020-02-28')]


@pytest.fixture
def velSeries(tmp_path):
    ''' Two layers, vx increases by 10 m/yr per 1-km pixel, vy=0 '''
    vx = np.tile(np.arange(0, 1000, 10, dtype='float32'), (100, 1))
    profile = dict(driver='GTiff', width=100, height=100, count=1,
                   dtype='float32', crs='EPSG:3413', nodata=-2.e9,
                   transform=from_origin(0, -1000e3, 1000, 1000))
    fileNames = []
    for i in range(len(DATES)):
        for band, data in zip(['vx', 'vy'], [vx, np.zeros_like(vx)]):
            with rasterio.open(tmp_path / f'vel{i}.{band}.tif', 'w',
                               **profile) as dst:
                dst.write(data, 1)
        fileNames.append(str(tmp_path / f'vel{i}.*'))
    mySeries = nisar.nisarVelSeries()
    mySeries.readSeriesFromTiff(fileNames, dates=DATES)
    return mySeries


@pytest.fixture
def cv(tmp_path):
    ''' One GPS file per point, with a constant speed '''
    toLatLon = pyproj.Transformer.from_crs(3413, 4326)
    cvFiles = []
    for i, speed in enumerate(SPEEDS):
        lat, lon = toLatLon.transform(speed * 100, -1050500.)
        cvFile = tmp_path / f'pt{i}.dat'
        cvFile.write_text(''.join(
            f'{date}, P{i}, {lat}, {lon}, {speed}, 1, 0, 1, {speed}, 1\n'
            for date in ['2020-01-15', '2020-02-15']))
        cvFiles.append(str(cvFile))
    return nisar.cvPoints(cvFiles, epsg=3413)


@pytest.mark.parametrize('minv, maxv', [(0, 1000), (400, 1000), (0, 400)])
def test_thresholds_belong_to_selected_points(cv, velSeries, minv, maxv):
    speeds = np.array([v for v in SPEEDS if minv <= v < maxv])
    expected = np.sqrt(10**2 + (0.03 * speeds)**2)

    result = cv.timeSeriesDifferences(velSeries, minv, maxv)
    np.testing.assert_allclose(result['vxGPS'], [speeds, speeds])
    np.testing.assert_allclose(result['threshvx'], [expected, expected])
    assert result['threshvy'].shape == result['vy'].shape

    df, _ = cv.timeSeriesStats(velSeries, minv, maxv)
    np.testing.assert_allclose(df['Threshold']['x'], expected)
