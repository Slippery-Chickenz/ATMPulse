from typing import Literal, Type

TrackerParam = Literal["NumIterations",
                       "dt",
                       "Tolerance" ,
                       "Sensitivity" ,
                       "Range",
                       "Falloff",
                       "PulseAmplitude",
                       "PulseTau",
                       "NumShots",
                       "Rolling",
                       "PinkNoiseLevel",
                       "WhiteNoiseLevel",
                       "ToneFreqs",
                       "ToneAmps",
                       "GainHistorySize",
                       "DynamicGainRatio",
                       "RollingAvgSize",
                       "FilterRatio",
                       "k_p/sens",
                       "k_p",
                       "k_i",
                       "k_d",
                       "Seed",
                       "FeedbackMethod",
                       "VariableResonance"]

ParamDict = dict[TrackerParam, float | list[float] | str]

class TrackerParams:

    # Default parameters to use across a sweep
    defaultParams: ParamDict = {
    "NumIterations": 100000,
    "dt": 100e-6,
    "Tolerance" : 0.0,
    "Sensitivity" : 1.0,
    "Range": 10000,
    "Falloff": 0.5,
    "PulseAmplitude": 100,
    "PulseTau": 0.5,
    "Rolling": 0,
    "NumShots": 100,
    "PinkNoiseLevel": 0.00,
    "WhiteNoiseLevel": 0.00,
    "ToneFreqs": [700.0, 200, 70, 20, 5],
    "ToneAmps": 0.00,
    "GainHistorySize": 0,
    "DynamicGainRatio": 2,
    "RollingAvgSize": 1000,
    "FilterRatio": 0.4,
    "k_p/sens": 0.5,
    "k_i": 0.0,
    "k_d": 0.0,
    "Seed": 42,
    "FeedbackMethod": "ATM",
    "VariableResonance": "Constant",
    }

    def __init__(self, params: ParamDict) -> None:

        # Take the defaults if not specified
        paramsWithTones = dict(TrackerParams.defaultParams, **params)

        # Get the feedback method out of the dict
        if isinstance(paramsWithTones["FeedbackMethod"], str):
            self.feedbackMethod = paramsWithTones["FeedbackMethod"]
            paramsWithTones.pop("FeedbackMethod")
            if self.feedbackMethod == "ATM":
                paramsWithTones["NumShots"] = 1
        else:
            raise TypeError("FeedbackMethod parameter must be a string")

        # Get the feedback method out of the dict
        if isinstance(paramsWithTones["VariableResonance"], str):
            varRes = paramsWithTones["VariableResonance"]
            self.variableResonance: Literal["Constant", "Variable", "Skip", "Rolling"] = "Constant"
            match varRes:
                case "Variable":
                    self.variableResonance = "Variable"
                case "Skip":
                    self.variableResonance = "Skip"
                case "Rolling":
                    self.variableResonance = "Rolling"
            paramsWithTones.pop("VariableResonance")
        else:
            raise TypeError("VariableResonance parameter must be a string")

        if isinstance(paramsWithTones["ToneFreqs"], str):
            raise TypeError("ToneFreqs paramter must be either a float or a list of floats")

        # Handle the tone frequencies being a float or a list of floats
        self.toneFreqs: list[float] = (paramsWithTones["ToneFreqs"] 
                                       if isinstance(paramsWithTones["ToneFreqs"], list)
                                       else [paramsWithTones["ToneFreqs"]])
        paramsWithTones.pop("ToneFreqs")

        if isinstance(paramsWithTones["ToneAmps"], str):
            raise TypeError("ToneAmps paramter must be either a float or a list of floats")
        # Handle the tone amplitudes being a float or a list of floats
        self.toneAmps: list[float] = (paramsWithTones["ToneAmps"] 
                                       if isinstance(paramsWithTones["ToneAmps"], list)
                                       else [paramsWithTones["ToneAmps"]])
        paramsWithTones.pop("ToneAmps")

        # Construct the tracker parameters without the tone frequencies
        self.params: dict[TrackerParam, float] = {}
        for name in paramsWithTones:
            val = paramsWithTones[name]
            if not isinstance(val, (float, int)):
                raise TypeError("{} is not declared as a float "
                                "(it is a {})".format(name, type(val)))
            self.params[name] = val

        # If the gain was not specified then use the ratio of gain to sensitivity to define it
        if "k_p" not in self.params:
            self.params["k_p"] = self.params["Sensitivity"] * self.params["k_p/sens"]

        return

    def getParam(self, param: TrackerParam) -> float:
        if param == "ToneFreqs":
            return self.toneFreqs[0]
        if param == "ToneAmps":
            return self.toneAmps[0]
        return self.params[param]

    def getParams(self) -> dict[TrackerParam, float]:
        return self.params

    def getToneFreqs(self) -> list[float]:
        return self.toneFreqs
    def getToneAmps(self) -> list[float]:
        return self.toneAmps
    
    def getFeedbackMethod(self) -> str:
        return self.feedbackMethod

    def getVariableResonance(self) -> Literal["Constant", "Variable", "Skip", "Rolling"]:
        return self.variableResonance



