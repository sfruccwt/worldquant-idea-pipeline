"""Read-only eligibility follow-up on synthetic completed simulations."""
from datetime import datetime,timezone
import unittest
from ml_receipt import select_points, classify, ev


def at(ts):
    return datetime.fromtimestamp(ts,tz=timezone.utc).isoformat()


def record(i,ts=0,value=None,owner="person",stage="expired"):
    a="dummy"+str(i)
    link=ev.path(a,ev.PROD)
    body=None if value is None else dict(schema=dict(name="prodCorrelation"),max=value)
    return dict(id=str(i),alpha=a,detail=dict(author=owner,id=a),stage=stage,ml=dict(mode="fit"),
                checks=[dict(at=at(ts),path=link,status=200,body=body)])


class ReceiptTests(unittest.TestCase):
    def test_censoring(self):
        groups=[(1,[record(1,2),record(2,1),record(5,0,.82,stage="prod_overlap")]),
                (2,[record(3,8),record(4,3,.90,stage="prod_overlap")]),
                (3,[record(6,7,owner="elsewhere"),record(7,6,stage="failed"),record(8,4000)])]
        plan=select_points(groups,"person",5000)
        self.assertEqual([p["task"] for p in plan],["5","2","3","4"])
        self.assertTrue(all(p["path"].endswith("/correlations/prod") for p in plan))
        self.assertEqual(plan[-1]["previous"],.90)

    def test_sample_limits(self):
        groups=[(k,[record(k,k)]) for k in range(8)]
        self.assertEqual([p["task"] for p in select_points(groups,"person",10000)],["0","4","7"])
        one=record(20,2,value=.67)
        rows=select_points([(11,[one])],"person",6000)
        self.assertEqual(len(rows),1)
        with self.assertRaises(ValueError):
            select_points([(1,[one]),(2,[one])],"person",6000)

    def test_empty_is_not_an_outcome(self):
        trial=record(5,1)
        point=select_points([(1,[trial])],"person",6000)[0]
        reply=trial["checks"][0]
        self.assertEqual(classify(point,reply),{"result":"empty"})
        self.assertEqual(classify(point,dict(reply,status=429))["result"],"stop")
        other=record(5,2,.44)["checks"][0]
        self.assertEqual(classify(point,other),{"result":"measured","value":.44})
        with self.assertRaises(ValueError):
            classify(point,dict(other,path=ev.path("other",ev.PROD)))


if __name__=="__main__":
    unittest.main()
