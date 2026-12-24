"""Verify regional availability checks with simulated account replies."""
from pathlib import Path
import tempfile
import unittest
from discovery_book import read
from ml_markets import menu, read_scope


def synthetic():
    def choices(a):
        return dict(choices={"instrumentType":{"EQUITY":a}})
    def values(a):
        return [{"value":v} for v in a]
    def region(r):
        return choices(dict(region={k:values(v) for k,v in r.items()}))
    settings = dict(region=choices(values(["EUR","KOR","CHN","ASI","ALL"])),
                    delay=region(dict(EUR=[1],KOR=[1],CHN=[0],ASI=[1])),
                    universe=region(dict(EUR=["TOP2500"],KOR=["TOP600"],CHN=["TOP2000U"],ASI=["LIMITED"])),
                    neutralization=region(dict(EUR=["INDUSTRY"],KOR=["INDUSTRY"])))
    return {"actions":{"POST":{"settings":{"children":settings}}}}


class MarketsTests(unittest.TestCase):
    def test_fields_are_queried_only_on_open_markets(self):
        self.assertEqual(set(menu(synthetic())), {"EUR","CHN","KOR","ASI"})
        for kind in ("complete","stop","throttle"):
            requests=[]
            def api(path,method="GET"):
                requests.append([method,path])
                if method=="OPTIONS":
                    return dict(status=200,body=synthetic())
                self.assertEqual(method,"GET")
                self.assertTrue(path.startswith("/data-fields?"))
                if kind=="throttle":
                    return dict(status=429,body="")
                return dict(status=200,body=dict(results=[dict(id="returns",type="MATRIX")]))
            def allowed(action):
                self.assertEqual(action,"study")
                return kind!="stop" or len(requests)<2
            with tempfile.TemporaryDirectory() as d:
                path=Path(d)
                read_scope(path,{},allowed,api)
                read_scope(path,{},allowed,api)
                groups=read(path/"regional-scope.json")["fields"]
                keys={"EUR","KOR"} if kind=="complete" else {"EUR"}
                self.assertEqual(set(groups),keys)
                self.assertEqual(len(requests),1+len(keys))
                if kind!="throttle":
                    self.assertEqual(groups["EUR"]["definitions"]["returns"]["type"],"MATRIX")


if __name__ == "__main__":
    unittest.main()
