# Текущая формула risk_score: база по срочности * компонент по ЧСС * множитель по диагнозу
# Известное несоответствие (намеренно НЕ исправляется): docstring функции обещает
# сложение базы и компонента ЧСС, но код их перемножает, поэтому при нормальной ЧСС
# риск равен нулю даже для инфаркта. Тесты фиксируют текущее поведение.

import allure
import pytest

from ecg_interpreter.ecg.risk_analyser import risk_score
from ecg_interpreter.models.ecg_data import Rhythm, STSegment

# Значения из consts/consts.py, вынесенные в именованные константы,
# чтобы при падении теста было видно, какая часть формулы не совпала
BASE_RISK_BY_URGENCY_NONE = 0.0
BASE_RISK_BY_URGENCY_PLANNED = 25.0
BASE_RISK_BY_URGENCY_URGENT = 80.0

# При нормальной ЧСС компонент 0.0, при бради-/тахикардии значение 5.0
# из таблицы заменяется на 0.2
HEART_RATE_COMPONENT_NORMAL = 0.0
HEART_RATE_COMPONENT_ABNORMAL = 0.2

DIAGNOSIS_MULTIPLIER_NORMAL = 1.0
DIAGNOSIS_MULTIPLIER_BRADYCARDIA = 1.2
DIAGNOSIS_MULTIPLIER_TACHYCARDIA = 1.2
DIAGNOSIS_MULTIPLIER_ARRHYTHMIA = 1.4
DIAGNOSIS_MULTIPLIER_PREVIOUS_INFARCTION = 1.45
DIAGNOSIS_MULTIPLIER_ISCHEMIA = 1.5
DIAGNOSIS_MULTIPLIER_SUSPECTED_INFARCTION = 1.8
DIAGNOSIS_MULTIPLIER_INFARCTION = 2.0


@allure.epic("Unit-тесты учебного проекта ЭКГ")
@allure.feature("Расчёт показателя риска")
class TestRiskScore:
    @pytest.mark.parametrize(
        ("reading_params", "expected_risk"),
        [
            pytest.param(
                {"heart_rate": 75.0},
                BASE_RISK_BY_URGENCY_NONE
                * HEART_RATE_COMPONENT_NORMAL
                * DIAGNOSIS_MULTIPLIER_NORMAL,
                id="normal-heart-rate-gives-zero-risk",
            ),
            pytest.param(
                {"heart_rate": 45.0},
                BASE_RISK_BY_URGENCY_PLANNED
                * HEART_RATE_COMPONENT_ABNORMAL
                * DIAGNOSIS_MULTIPLIER_BRADYCARDIA,
                id="bradycardia-risk",
            ),
            pytest.param(
                {"heart_rate": 120.0},
                BASE_RISK_BY_URGENCY_PLANNED
                * HEART_RATE_COMPONENT_ABNORMAL
                * DIAGNOSIS_MULTIPLIER_TACHYCARDIA,
                id="tachycardia-risk",
            ),
            pytest.param(
                {"heart_rate": 45.0, "rhythm": Rhythm.IRREGULAR},
                BASE_RISK_BY_URGENCY_PLANNED
                * HEART_RATE_COMPONENT_ABNORMAL
                * DIAGNOSIS_MULTIPLIER_ARRHYTHMIA,
                id="arrhythmia-with-bradycardia-risk",
            ),
        ],
    )
    @allure.story("Позитивные сценарии: текущая формула расчёта")
    @allure.severity(allure.severity_level.CRITICAL)
    @allure.title("risk_score: {reading_params} -> {expected_risk}")
    def test_risk_score_multiplies_base_component_and_multiplier(
        self,
        make_reading,
        reading_params: dict,
        expected_risk: float,
    ) -> None:
        reading = make_reading(**reading_params)

        with allure.step("Вычисляем показатель риска"):
            result = risk_score(reading)

        assert result == pytest.approx(expected_risk), (
            f"Ожидался риск {expected_risk} по формуле "
            f"база * компонент ЧСС * множитель диагноза, получен {result}"
        )

    @pytest.mark.parametrize(
        ("reading_params", "expected_risk"),
        [
            # При нормальной ЧСС компонент 0.0 обнуляет риск даже для инфаркта —
            # это текущее (известно-некорректное) поведение, которое тесты фиксируют
            pytest.param(
                {"heart_rate": 75.0, "st_segment": STSegment.ELEVATION, "q_wave": True},
                BASE_RISK_BY_URGENCY_URGENT
                * HEART_RATE_COMPONENT_NORMAL
                * DIAGNOSIS_MULTIPLIER_INFARCTION,
                id="infarction-with-normal-heart-rate-is-zero-current-behavior",
            ),
            pytest.param(
                {"heart_rate": 150.0, "st_segment": STSegment.ELEVATION, "q_wave": True},
                BASE_RISK_BY_URGENCY_URGENT
                * HEART_RATE_COMPONENT_ABNORMAL
                * DIAGNOSIS_MULTIPLIER_INFARCTION,
                id="infarction-with-tachycardia-risk",
            ),
            pytest.param(
                {"heart_rate": 150.0, "st_segment": STSegment.ELEVATION},
                BASE_RISK_BY_URGENCY_URGENT
                * HEART_RATE_COMPONENT_ABNORMAL
                * DIAGNOSIS_MULTIPLIER_SUSPECTED_INFARCTION,
                id="suspected-infarction-with-tachycardia-risk",
            ),
            pytest.param(
                {"heart_rate": 45.0, "st_segment": STSegment.DEPRESSION},
                BASE_RISK_BY_URGENCY_PLANNED
                * HEART_RATE_COMPONENT_ABNORMAL
                * DIAGNOSIS_MULTIPLIER_ISCHEMIA,
                id="ischemia-with-bradycardia-risk",
            ),
            pytest.param(
                {"heart_rate": 120.0, "q_wave": True},
                BASE_RISK_BY_URGENCY_PLANNED
                * HEART_RATE_COMPONENT_ABNORMAL
                * DIAGNOSIS_MULTIPLIER_PREVIOUS_INFARCTION,
                id="previous-infarction-with-tachycardia-risk",
            ),
        ],
    )
    @allure.story("Диагностические правила и текущая формула")
    @allure.severity(allure.severity_level.CRITICAL)
    @allure.title("risk_score: {reading_params} -> {expected_risk}")
    def test_risk_score_for_diagnostic_rules(
        self,
        make_reading,
        reading_params: dict,
        expected_risk: float,
    ) -> None:
        reading = make_reading(**reading_params)

        with allure.step("Вычисляем показатель риска для диагностического правила"):
            result = risk_score(reading)

        assert result == pytest.approx(expected_risk), (
            f"Ожидался риск {expected_risk} по текущей формуле "
            f"база * компонент ЧСС * множитель диагноза, получен {result}"
        )

    @allure.story("Негативный сценарий: вместо измерения передан None")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_risk_score_none_data_raises_value_error(self) -> None:
        with allure.step("Проверяем исключение для None вместо ECGData"), \
             pytest.raises(ValueError, match="Данные ЭКГ не могут быть пустыми"):
            risk_score(None)

    @pytest.mark.parametrize(
        ("reading_params", "expected_message"),
        [
            pytest.param(
                {"heart_rate": 400.0, "st_segment": STSegment.ELEVATION, "q_wave": True},
                "Значение ЧСС физиологически невозможно",
                id="invalid-heart-rate-checked-before-diagnostic-rules",
            ),
            pytest.param(
                {"heart_rate": -1.0},
                "Значение ЧСС не может быть отрицательным",
                id="negative-heart-rate",
            ),
            pytest.param(
                {"heart_rate": -100.0},
                "Значение ЧСС не может быть отрицательным",
                id="deeply-negative-heart-rate",
            ),
            pytest.param(
                {"heart_rate": float("nan"), "rhythm": Rhythm.IRREGULAR},
                "Значение ЧСС должно быть конечным числом",
                id="nan-heart-rate",
            ),
        ],
    )
    @allure.story("Негативные сценарии: валидация ЧСС до расчёта риска")
    @allure.severity(allure.severity_level.NORMAL)
    def test_risk_score_invalid_heart_rate_raises_value_error(
        self,
        make_reading,
        reading_params: dict,
        expected_message: str,
    ) -> None:
        # validate_heart_rate вызывается раньше правил интерпретации
        reading = make_reading(**reading_params)

        with allure.step("Проверяем исключение для некорректной ЧСС"), \
             pytest.raises(ValueError, match=expected_message):
            risk_score(reading)
