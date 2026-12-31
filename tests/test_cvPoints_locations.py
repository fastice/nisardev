import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pyproj
import pytest
import rasterio
from rasterio.transform import from_origin

import nisardev as nisar

matplotlib.use('Agg')

# The first point is where the maps have no data, the second is stationary
X = np.array([5500., 20500., 50500., 80500.])
SPEEDS = [3., 0., 505., 805.]
DATES = [('2020-01-01', '2020-01-31'), ('2020-02-01', '2020-02-28')]


@pytest.fixture
def fileNames(tmp_path):
    ''' Two maps, vx increases by 10 m/yr per 1-km pixel, vy=0 '''
    vx = np.tile(np.arange(0, 1000, 10, dtype='float32'), (100, 1))
    vy = np.zeros_like(vx)
    vx[:, :10], vy[:, :10] = -2.e9, -2.e9
    profile = dict(driver='GTiff', width=100, height=100, count=1,
                   dtype='float32', crs='EPSG:3413', nodata=-2.e9,
                   transform=from_origin(0, -1000e3, 1000, 1000))
    names = []
    for i in range(len(DATES)):
        for band, data in zip(['vx', 'vy'], [vx, vy]):
            with rasterio.open(tmp_path / f'vel{i}.{band}.tif', 'w',
                               **profile) as dst:
                dst.write(data, 1)
        names.append(str(tmp_path / f'vel{i}.*'))
    return names


@pytest.fixture
def velSeries(fileNames):
    mySeries = nisar.nisarVelSeries()
    mySeries.readSeriesFromTiff(fileNames, dates=DATES)
    return mySeries


@pytest.fixture
def velMap(velSeries):
    return velSeries.velMaps[0]


@pytest.fixture
def cv(tmp_path):
    lat, lon = pyproj.Transformer.from_crs(3413, 4326).transform(
        X, np.full(X.shape, -1050500.))
    cvFile = tmp_path / 'cv.dat'
    cvFile.write_text(''.join(f'{a} {b} 0 {v} 0 0\n'
                              for a, b, v in zip(lat, lon, SPEEDS)))
    return nisar.cvPoints(str(cvFile), epsg=3413)


@pytest.fixture
def ax():
    fig, ax = plt.subplots()
    yield ax
    plt.close(fig)


@pytest.mark.parametrize('units, scale', [('m', 1), ('km', 0.001)])
@pytest.mark.parametrize('vel, date', [('velMap', None),
                                       ('velSeries', '2020-01-15'),
                                       ('velSeries', None)])
def test_plot_locations_with_valid_data(cv, ax, request, vel, date, units,
                                        scale):
    vel = request.getfixturevalue(vel)
    cv.plotAllCVLocs(vel=vel, date=date, units=units, ax=ax)
    cv.plotVRangeCVLocs(0, 600, vel=vel, date=date, units=units, ax=ax)
    allPts, rangePts = [line.get_xdata() for line in ax.lines]
    np.testing.assert_allclose(allPts, X[1:] * scale)
    np.testing.assert_allclose(rangePts, X[1:3] * scale)


@pytest.mark.parametrize('units', ['m', 'km'])
def test_interpolated_velocity_does_not_depend_on_units(cv, velMap, units):
    np.testing.assert_allclose(cv.vAllData(velMap, units=units)[0],
                               [np.nan, 200, 500, 800])
    np.testing.assert_allclose(cv.vRangeData(velMap, 100, 600, units=units)[0],
                               500)
    # units given by position
    np.testing.assert_allclose(cv.vAllData(velMap, units)[0],
                               [np.nan, 200, 500, 800])


@pytest.mark.parametrize('units, scale', [('m', 1), ('km', 0.001)])
def test_zero_points(cv, units, scale):
    x, y = cv.xyZero(units=units)
    np.testing.assert_allclose(x, [20500 * scale])
    np.testing.assert_allclose(y, [-1050500 * scale])
