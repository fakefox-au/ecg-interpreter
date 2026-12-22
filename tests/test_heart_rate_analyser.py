import allure
import pytest

from ecg_interpreter.ecg.heart_rate_analyser import (
    analyze_heart_rate,
    average_heart_rate,
    heart_rate_range,
)
from ecg_interpreter.models.ecg_data import ECGData
from ecg_interpreter.models.interpretation import Diagnosis


@allure.epic("Unit-тесты учебного проекта ЭКГ")
@allure.feature("Анализ частоты сердечных сокращений")
class TestAnalyzeHeartRate:
    @pytest.mark.parametrize(
        ("heart_rate", "expected_diagnosis"),
        [
            # классы эквивалентности: глубина каждого диапазона
            pytest.param(30.0, Diagnosis.BRADYCARDIA, id="30-deep-inside-bradycardia-range"),
            pytest.param(45.0, Diagnosis.BRADYCARDIA, id="45-typical-bradycardia-value"),
            pytest.param(75.0, Diagnosis.NORMAL, id="75-typical-normal-value"),
            pytest.param(150.0, Diagnosis.TACHYCARDIA, id="150-deep-inside-tachycardia-range"),
            # граничные значения: непосредственно на границах нормы
            pytest.param(0.0, Diagnosis.BRADYCARDIA, id="zero-is-bradycardia"),
            pytest.param(
                59.9,
                Diagnosis.BRADYCARDIA,
                id="59_9-just-below-lower-boundary-60",
            ),
            pytest.param(
                59.99,
                Diagnosis.BRADYCARDIA,
                id="59_99-epsilon-below-lower-boundary-60",
            ),
            pytest.param(60.0, Diagnosis.NORMAL, id="60-on-lower-boundary-is-normal"),
            pytest.param(
                60.01,
                Diagnosis.NORMAL,
                id="60_01-epsilon-above-lower-boundary-60",
            ),
            pytest.param(100.0, Diagnosis.NORMAL, id="100-on-upper-boundary-is-normal"),
            pytest.param(
                99.99,
                Diagnosis.NORMAL,
                id="99_99-epsilon-below-upper-boundary-100",
            ),
            pytest.param(
                100.01,
                Diagnosis.TACHYCARDIA,
                id="100_01-epsilon-above-upper-boundary-100",
            ),
            pytest.param(
                100.1,
                Diagnosis.TACHYCARDIA,
                id="100_1-just-above-upper-boundary-100",
            ),
            # граничные значения: границы допустимого диапазона ЧСС
            pytest.param(300.0, Diagnosis.TACHYCARDIA, id="300-on-maximum-is-tachycardia"),
        ],
    )
    @allure.story("Граничные и эквивалентные значения ЧСС")
    @allure.severity(allure.severity_level.NORMAL)
    @allure.title("analyze_heart_rate({heart_rate}) -> {expected_diagnosis}")
    def test_analyze_heart_rate_classifies_boundary_values(
        self,
        heart_rate: float,
        expected_diagnosis: Diagnosis,
    ) -> None:
        with allure.step(f"Классифицируем значение ЧСС {heart_rate}"):
            result = analyze_heart_rate(heart_rate)

        assert result == expected_diagnosis, (
            f"Ожидалось, что ЧСС {heart_rate} будет отнесена к диагнозу "
            f"{expected_diagnosis.value!r}, но получено {result.value!r}"
        )

    @pytest.mark.parametrize(
        ("heart_rate", "expected_message"),
        [
            pytest.param(
                None,
                "Значение ЧСС не может быть пустыми",
                id="none-is-rejected",
            ),
            # значения в глубину негативного диапазона, не только у границы
            pytest.param(
                -1.0,
                "Значение ЧСС не может быть отрицательным",
                id="negative-value-is-rejected",
            ),
            pytest.param(
                -100.0,
                "Значение ЧСС не может быть отрицательным",
                id="deeply-negative-value-is-rejected",
            ),
            pytest.param(
                -float("inf"),
                "Значение ЧСС не может быть отрицательным",
                id="negative-infinity-is-rejected",
            ),
            # значения в глубину диапазона выше максимума, не только у границы
            pytest.param(
                300.001,
                "Значение ЧСС физиологически невозможно",
                id="epsilon-above-300-is-rejected",
            ),
            pytest.param(
                400.0,
                "Значение ЧСС физиологически невозможно",
                id="value-far-above-300-is-rejected",
            ),
            pytest.param(
                1000.0,
                "Значение ЧСС физиологически невозможно",
                id="extreme-value-above-300-is-rejected",
            ),
            pytest.param(
                float("inf"),
                "Значение ЧСС физиологически невозможно",
                id="positive-infinity-is-rejected",
            ),
            pytest.param(
                float("nan"),
                "Значение ЧСС должно быть конечным числом",
                id="nan-is-rejected",
            ),
        ],
    )
    @allure.story("Негативные сценарии: некорректная ЧСС")
    @allure.severity(allure.severity_level.NORMAL)
    @allure.title("analyze_heart_rate({heart_rate}) выбрасывает ValueError")
    def test_analyze_heart_rate_invalid_value_raises_value_error(
        self,
        heart_rate,
        expected_message: str,
    ) -> None:
        with allure.step(f"Проверяем исключение для значения {heart_rate!r}"), \
             pytest.raises(ValueError, match=expected_message) as exc_info:
            analyze_heart_rate(heart_rate)

        assert expected_message in str(exc_info.value), (
            f"Сообщение об ошибке должно содержать {expected_message!r}, "
            f"получено {str(exc_info.value)!r}"
        )


@allure.epic("Unit-тесты учебного проекта ЭКГ")
@allure.feature("Агрегаты по частоте сердечных сокращений")
class TestAverageHeartRate:
    @allure.story("Позитивный сценарий: среднее по набору")
    @allure.severity(allure.severity_level.NORMAL)
    def test_average_heart_rate_returns_mean_of_dataset(
        self,
        heart_rate_dataset: list[ECGData],
    ) -> None:
        with allure.step("Вычисляем среднее ЧСС для набора из 4 измерений"):
            result = average_heart_rate(heart_rate_dataset)

        assert result == pytest.approx(86.25), (
            f"Среднее ЧСС должно быть равно 86.25 (60 + 75 + 90 + 120) / 4, "
            f"получено {result}"
        )

    @pytest.mark.parametrize(
        ("heart_rates", "expected_average"),
        [
            pytest.param([90.0, 60.0, 60.0], 70.0, id="duplicates-count-separately"),
            pytest.param(
                [120.0, 60.0, 110.0, 55.0],
                86.25,
                id="unsorted-readings",
            ),
            pytest.param([72.1, 73.2], 72.65, id="fractional-precision"),
            pytest.param([59.9, 100.1], 80.0, id="boundary-fractional-values"),
            pytest.param([0.0, 300.0], 150.0, id="minimum-and-maximum-heart-rate"),
            pytest.param([45.0, 45.0, 45.0], 45.0, id="bradycardia-values"),
            pytest.param([75.0, 85.0, 95.0], 85.0, id="normal-range-values"),
            pytest.param([120.0, 140.0], 130.0, id="tachycardia-values"),
            pytest.param([60, 75, 90, 120], 86.25, id="mixed-integer-and-float-values"),
        ],
    )
    @allure.story("Позитивные сценарии: разные наборы входных значений")
    @allure.severity(allure.severity_level.NORMAL)
    @allure.title("average_heart_rate: набор {heart_rates} -> {expected_average}")
    def test_average_heart_rate_with_various_datasets(
        self,
        make_reading,
        heart_rates: list,
        expected_average: float,
    ) -> None:
        dataset = [make_reading(heart_rate=heart_rate) for heart_rate in heart_rates]

        with allure.step(f"Вычисляем среднее ЧСС для набора {heart_rates}"):
            result = average_heart_rate(dataset)

        assert result == pytest.approx(expected_average), (
            f"Среднее ЧСС набора {heart_rates} должно быть равно "
            f"{expected_average}, получено {result}"
        )

    @allure.story("Позитивный сценарий: среднее одного измерения")
    @allure.severity(allure.severity_level.MINOR)
    def test_average_heart_rate_single_reading_returns_its_heart_rate(
        self,
        single_reading_dataset: list[ECGData],
    ) -> None:
        with allure.step("Вычисляем среднее ЧСС для набора с одним измерением"):
            result = average_heart_rate(single_reading_dataset)

        assert result == pytest.approx(80.0), (
            f"Для набора из одного измерения среднее равно самой ЧСС (80.0), "
            f"получено {result}"
        )

    @pytest.mark.parametrize(
        "dataset_fixture",
        [
            pytest.param("empty_dataset", id="empty-dataset"),
            pytest.param("none-dataset", id="none-instead-of-dataset"),
        ],
    )
    @allure.story("Негативные сценарии: пустой набор")
    @allure.severity(allure.severity_level.NORMAL)
    def test_average_heart_rate_empty_dataset_raises_value_error(
        self,
        request: pytest.FixtureRequest,
        dataset_fixture: str,
    ) -> None:
        dataset = None if dataset_fixture == "none-dataset" else request.getfixturevalue(dataset_fixture)

        with allure.step("Проверяем исключение для пустого набора"), \
             pytest.raises(ValueError, match="Список измерений не может быть пустым"):
            average_heart_rate(dataset)


@allure.epic("Unit-тесты учебного проекта ЭКГ")
@allure.feature("Агрегаты по частоте сердечных сокращений")
class TestHeartRateRange:
    @allure.story("Позитивный сценарий: диапазон по набору")
    @allure.severity(allure.severity_level.NORMAL)
    def test_heart_rate_range_returns_min_and_max_values(
        self,
        heart_rate_dataset: list[ECGData],
    ) -> None:
        with allure.step("Ищем минимальную и максимальную ЧСС"):
            result = heart_rate_range(heart_rate_dataset)

        assert result == pytest.approx((60.0, 120.0)), (
            f"Ожидался диапазон ЧСС (60.0, 120.0), получен {result}"
        )

    @pytest.mark.parametrize(
        ("heart_rates", "expected_range"),
        [
            pytest.param([75.0], (75.0, 75.0), id="single-reading"),
            pytest.param([80.0, 80.0, 80.0], (80.0, 80.0), id="identical-values"),
            pytest.param(
                [75.0, 120.0, 55.0, 90.0],
                (55.0, 120.0),
                id="unsorted-readings",
            ),
            pytest.param(
                [100.1, 59.9, 100.1],
                (59.9, 100.1),
                id="fractional-values-with-repeated-extremes",
            ),
            pytest.param(
                [0.0, 150.0, 300.0],
                (0.0, 300.0),
                id="minimum-and-maximum-heart-rate",
            ),
            pytest.param(
                [45.0, 150.0, 75.0],
                (45.0, 150.0),
                id="bradycardia-and-tachycardia-values",
            ),
            pytest.param([60, 100, 75], (60, 100), id="mixed-integer-values"),
        ],
    )
    @allure.story("Позитивные сценарии: разные порядки и составы наборов")
    @allure.severity(allure.severity_level.NORMAL)
    @allure.title("heart_rate_range: набор {heart_rates} -> {expected_range}")
    def test_heart_rate_range_with_various_datasets(
        self,
        make_reading,
        heart_rates: list,
        expected_range: tuple,
    ) -> None:
        dataset = [make_reading(heart_rate=heart_rate) for heart_rate in heart_rates]

        with allure.step(f"Ищем диапазон ЧСС для набора {heart_rates}"):
            result = heart_rate_range(dataset)

        assert result == pytest.approx(expected_range), (
            f"Диапазон ЧСС набора {heart_rates} должен быть равен "
            f"{expected_range}, получен {result}"
        )

    @allure.story("Позитивный сценарий: диапазон одного измерения")
    @allure.severity(allure.severity_level.MINOR)
    def test_heart_rate_range_single_reading_returns_equal_values(
        self,
        single_reading_dataset: list[ECGData],
    ) -> None:
        with allure.step("Ищем диапазон для набора с одним измерением"):
            result = heart_rate_range(single_reading_dataset)

        assert result == pytest.approx((80.0, 80.0)), (
            f"Для одного измерения минимум и максимум совпадают и равны 80.0, "
            f"получен {result}"
        )

    @allure.story("Негативный сценарий: пустой набор")
    @allure.severity(allure.severity_level.NORMAL)
    def test_heart_rate_range_empty_dataset_raises_value_error(
        self,
        empty_dataset: list[ECGData],
    ) -> None:
        with allure.step("Проверяем исключение для пустого набора"), \
             pytest.raises(ValueError, match="iterable argument is empty"):
            heart_rate_range(empty_dataset)

    @allure.story("Негативный сценарий: вместо набора передан None")
    @allure.severity(allure.severity_level.NORMAL)
    def test_heart_rate_range_none_dataset_raises_type_error(self) -> None:
        with allure.step("Проверяем исключение для None вместо набора"), \
             pytest.raises(TypeError, match="NoneType"):
            heart_rate_range(None)

    @allure.story("Особенность реализации: валидаторы не вызываются")
    @allure.severity(allure.severity_level.MINOR)
    def test_heart_rate_range_does_not_validate_heart_rates(
        self,
        make_reading,
    ) -> None:
        # heart_rate_range не проверяет значения ЧСС — возвращает их как есть
        dataset = [
            make_reading(heart_rate=-5.0),
            make_reading(heart_rate=400.0),
        ]

        with allure.step("Вычисляем диапазон набора с некорректными значениями ЧСС"):
            result = heart_rate_range(dataset)

        assert result == pytest.approx((-5.0, 400.0)), (
            f"Функция не валидирует ЧСС и должна вернуть исходные значения "
            f"(-5.0, 400.0), получен {result}"
        )
