"""Regression checks for incomplete or confounded replay comparisons."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import report


class ComparisonIntegrity(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.selected=[{"game_id":f"g{i:02d}","seed":i+1,"model_player":1,
                        "tribe1":"Imperius","tribe2":"Bardur"} for i in range(2)]
        self.write(self.root/"manifest.json",{"selected":self.selected})
        for name in ("baseline","candidate"):
            arm=self.root/name
            arm.mkdir()
            self.write(arm/"settings.json",{"binary_sha256":"same","env":{"width":4},"checkpoint":name})
            for entry in self.selected:
                folder=arm/entry["game_id"]
                folder.mkdir()
                self.write(folder/"result.json",{**entry,"score_result":"win","rules_result":None,
                    "end_reason":"action_cap","final_scores":[20,10],"turn":3})
                self.write(folder/"initial_state.json",{"board":[1,2]})
                self.write(folder/"commands.json",[{"moveType":10}])

    def write(self,path,value):
        path.write_text(json.dumps(value))

    def compare(self):
        with redirect_stdout(io.StringIO()):
            report.compare(self.root/"baseline",self.root/"candidate")
        return json.loads((self.root/"candidate/comparison.json").read_text())

    def test_matching_incomplete_subsets_are_rejected(self):
        for name in ("baseline","candidate"):
            (self.root/name/"g01/result.json").unlink()
        with self.assertRaisesRegex(AssertionError,"Incomplete paired"):
            self.compare()

    def test_changed_tribe_is_rejected(self):
        path=self.root/"candidate/g00/result.json"
        row=json.loads(path.read_text());row["tribe2"]="Imperius"
        self.write(path,row)
        with self.assertRaisesRegex(AssertionError,"manifest"):
            self.compare()

    def test_different_initial_board_is_rejected(self):
        self.write(self.root/"candidate/g00/initial_state.json",{"board":[2,1]})
        with self.assertRaisesRegex(AssertionError,"initial boards"):
            self.compare()

    def test_settings_changes_are_explicit(self):
        path=self.root/"candidate/settings.json"
        settings=json.loads(path.read_text());settings["env"]["width"]=8
        self.write(path,settings)
        value=self.compare()
        self.assertEqual(value["games"],2)
        self.assertEqual(value["settings_differences"]["env"],[{"width":4},{"width":8}])
        self.assertEqual(value["identical_trajectories"],2)


if __name__=="__main__":
    unittest.main()
