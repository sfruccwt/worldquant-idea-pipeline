"""A stored comparison must have exactly the same owner, job, formula, configuration and ID."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from ml_panel import SETTINGS
from ml_prior import contribution, prior_receipt, restore_known


def write(path,data):
    path.write_text(json.dumps(data),encoding="utf-8")


def series(a,values):
    return dict(status=200,path=f"/alphas/{a}/recordsets/daily-pnl",body=dict(
        schema=dict(name="daily-pnl"),records=[[str(day.date()),float(x)] for day,x in values.items()]))


class PriorTests(unittest.TestCase):
    def test_reference_proof(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            source=root/"source"
            dest=root/"new"
            dest.mkdir()
            (source/"daily-pnl").mkdir(parents=True)
            binding=dict(cycle=2,version="v",executor="actor")
            history=[dict(binding,folder="source",closed="then")]
            req=dict(type="REGULAR",settings=SETTINGS,regular="rank(close)")
            actual=dict(id="model",author="owner",regular=dict(code=req["regular"]),
                        settings=dict(SETTINGS,startDate="2014-01-01",endDate="2023-12-31"))
            row=dict(binding=binding,alpha="model",state="complete",dispatch=dict(status=201),
                     request=req,detail=actual,progress=dict(body=dict(alpha="model")))
            write(source/"binding.json",binding)
            write(source/"results-state.json",[row])
            reply=series("model",pd.Series([1,2],index=pd.to_datetime(["2016-01-04","2016-01-05"])))
            write(source/"daily-pnl"/"model.json",reply)
            self.assertEqual(prior_receipt(root,actual,req,history),(2,reply))
            self.assertIsNone(prior_receipt(root,dict(actual,author="unrelated"),req,history))
            self.assertIsNone(prior_receipt(root,actual,dict(req,regular="rank(vwap)"),history))
            self.assertIsNone(prior_receipt(root,actual,dict(req,settings=dict(SETTINGS,decay=7)),history))
            restore_known(dest,{"model":req},{"model":actual},history,lambda _: False)
            self.assertFalse((dest/"daily-pnl"/"model.json").exists())
            restore_known(dest,{"model":req},{"model":actual},history,lambda action: action=="study")
            self.assertEqual(json.loads((dest/"curve-sources.json").read_text()),{"model":2})
            write(source/"results-state.json",[dict(row,progress=dict(body=dict(alpha="wrong")))])
            self.assertIsNone(prior_receipt(root,actual,req,history))

    def test_omission_dates_and_exact_equality(self):
        with TemporaryDirectory() as directory:
            folder=Path(directory)
            (folder/"daily-pnl").mkdir()
            dates=pd.bdate_range("2014-01-01","2023-12-10")
            curve=pd.Series(np.cos(np.arange(len(dates))),index=dates)
            variant=curve+1
            variant.loc["2023":]=1.e9
            for a,r in (("model",variant),("ref",curve),("same",variant)):
                write(folder/"daily-pnl"/(a+".json"),series(a,r))
            result=contribution(folder,"model","ref")
            self.assertLess(result["end"],"2023")
            self.assertEqual(result["days"],result["differenceDays"])
            self.assertAlmostEqual(result["total"]["dailyMean"],1)
            self.assertEqual(result["validation"]["days"],len(curve.loc["2019":"2022"]))
            self.assertEqual(contribution(folder,"model","same")["differenceDays"],0)

    def test_admission_checks_both_omissions(self):
        from unittest.mock import patch
        from discovery_session import Session
        from ml_trial import PanelTrial
        with TemporaryDirectory() as directory:
            root=Path(directory)
            pnl=root/"daily-pnl"
            pnl.mkdir()
            trial=PanelTrial.__new__(PanelTrial)
            trial.folder=root
            trial.initial_id="initial"
            trial.jobs=[]
            trial.baselines={}
            trial.allowed=lambda step:step=="admit"
            trial.get_daily=lambda a:(pnl/(a+".json")).exists()
            fixed="rank(close)"
            trial.parents={"ref":dict(id="ref",settings=dict(SETTINGS,startDate="2014-01-01",
                                                endDate="2023-12-31"),regular=dict(code=fixed))}
            dates=pd.bdate_range("2014-01-01","2022-12-31")
            base=pd.Series(np.sin(np.arange(len(dates))),index=dates)
            for a,v in (("ref",2*base),("initial",base)):
                write(pnl/(a+".json"),series(a,v))
            model=dict(type="REGULAR",settings=SETTINGS,regular="rank(high)")
            with patch.object(Session,"review") as admit:
                for v in (base,2*base,base+1):
                    job=dict(alpha="new",request=model,controlCode=fixed,priorControl="ref",stage="ready")
                    write(pnl/"new.json",series("new",v))
                    trial.review(job)
                    if v.equals(base) or v.equals(2*base):
                        self.assertEqual(job["stage"],"unverified_learning")
                        admit.assert_not_called()
                    else:
                        self.assertEqual(job["sources"],["ref"])
                        self.assertEqual(job["omission"]["differenceDays"],len(dates))
                        admit.assert_called_once_with(job)
