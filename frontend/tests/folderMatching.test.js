import assert from "node:assert/strict";
import test from "node:test";

import { findMentionedFolder } from "../src/folderMatching.js";

const folders = [
  { folder_id: "cv", folder_name: "CV" },
  { folder_id: "research", folder_name: "Research" },
  { folder_id: "research-notes", folder_name: "Research Notes" },
  { folder_id: "r-and-d", folder_name: "R&D" },
];

test("finds a folder name case-insensitively in a question", () => {
  assert.equal(
    findMentionedFolder("Search only the hacking material folder", [
      { folder_id: "hacking", folder_name: "Hacking Material" },
    ])?.folder_id,
    "hacking"
  );
});

test("prefers the longest matching folder name", () => {
  assert.equal(
    findMentionedFolder("Search Research Notes only", folders)?.folder_id,
    "research-notes"
  );
});

test("matches punctuation in folder names without matching partial words", () => {
  assert.equal(findMentionedFolder("Search in R&D", folders)?.folder_id, "r-and-d");
  assert.equal(findMentionedFolder("Review the CVs", folders), undefined);
});
