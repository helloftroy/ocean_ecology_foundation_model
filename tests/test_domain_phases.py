"""training.domain_phases: a domain keeps only observations listed in its allowed phase indexes (J5c)."""

import unittest

import pandas as pd

from oefm.loader import filter_domain_phases, phase_membership


class TestDomainPhases(unittest.TestCase):
    def test_membership_and_filter(self):
        pilot = pd.DataFrame({"granule_key": ["g1", "g2", "g3", "g4"], "tile_id": ["F1", "C1", "C2", "F1"]})
        bgs = pd.DataFrame({"granule_key": ["g2", "g5", "g6"], "tile_id": ["C1", "C1", "F1"]})
        df = pd.concat([pilot, bgs], ignore_index=True).drop_duplicates(["granule_key", "tile_id"])
        dp = {"biogoship": ["biogoship_global"]}
        df = phase_membership(df, {"pilot_florida_gulf": pilot, "biogoship_global": bgs}, dp)
        self.assertEqual(df["in_biogoship_global"].tolist(), [False, True, False, False, True, True])
        df["domain"] = df["tile_id"].map({"F1": "florida", "C1": "biogoship", "C2": "biogoship"})
        out = filter_domain_phases(df, dp)
        # corridor g3/C2 (pilot only) dropped; Florida keeps everything, corridor g2/C1 and g5/C1 kept
        self.assertEqual(sorted(zip(out["granule_key"], out["tile_id"])),
                         [("g1", "F1"), ("g2", "C1"), ("g4", "F1"), ("g5", "C1"), ("g6", "F1")])
        self.assertIs(filter_domain_phases(df, {}), df)
        with self.assertRaises(ValueError):
            phase_membership(df, {"pilot_florida_gulf": pilot}, dp)


if __name__ == "__main__":
    unittest.main()
