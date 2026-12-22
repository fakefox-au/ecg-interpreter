import pytest

from ecg_interpreter.models.ecg_data import ECGData, Rhythm, STSegment


@pytest.fixture
def make_reading():
    def _make(
        *,
        heart_rate: float = 75.0,
        rhythm: Rhythm = Rhythm.REGULAR,
        st_segment: STSegment = STSegment.NORMAL,
        q_wave: bool = False,
    ) -> ECGData:
        return ECGData(
            heart_rate=heart_rate,
            rhythm=rhythm,
            st_segment=st_segment,
            q_wave=q_wave,
        )

    return _make


@pytest.fixture
def normal_reading(make_reading) -> ECGData:
    return make_reading(heart_rate=75.0)


@pytest.fixture
def bradycardia_reading(make_reading) -> ECGData:
    return make_reading(heart_rate=45.0)


@pytest.fixture
def tachycardia_reading(make_reading) -> ECGData:
    return make_reading(heart_rate=120.0)


@pytest.fixture
def arrhythmia_reading(make_reading) -> ECGData:
    return make_reading(heart_rate=75.0, rhythm=Rhythm.IRREGULAR)


@pytest.fixture
def ischemia_reading(make_reading) -> ECGData:
    return make_reading(heart_rate=75.0, st_segment=STSegment.DEPRESSION)


@pytest.fixture
def suspected_infarction_reading(make_reading) -> ECGData:
    return make_reading(heart_rate=75.0, st_segment=STSegment.ELEVATION)


@pytest.fixture
def infarction_reading(make_reading) -> ECGData:
    return make_reading(
        heart_rate=75.0,
        st_segment=STSegment.ELEVATION,
        q_wave=True,
    )


@pytest.fixture
def previous_infarction_reading(make_reading) -> ECGData:
    return make_reading(heart_rate=75.0, q_wave=True)


# Наборы измерений

@pytest.fixture
def empty_dataset() -> list[ECGData]:
    return []


@pytest.fixture
def heart_rate_dataset(make_reading) -> list[ECGData]:
    # Среднее: (60 + 75 + 90 + 120) / 4 = 86.25, диапазон: (60.0, 120.0)
    return [
        make_reading(heart_rate=60.0),
        make_reading(heart_rate=75.0),
        make_reading(heart_rate=90.0),
        make_reading(heart_rate=120.0),
    ]


@pytest.fixture
def single_reading_dataset(make_reading) -> list[ECGData]:
    return [make_reading(heart_rate=80.0)]
