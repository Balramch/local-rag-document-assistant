export function findMentionedFolder(question, folders) {
  const normalizedQuestion = question.normalize("NFKC");

  return [...folders]
    .filter((folder) => typeof folder.folder_name === "string")
    .sort((left, right) => right.folder_name.length - left.folder_name.length)
    .find((folder) => {
      const folderName = folder.folder_name.trim().normalize("NFKC");
      if (!folderName) return false;

      const escapedName = folderName.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      const folderPattern = new RegExp(
        `(^|[^\\p{L}\\p{N}_])${escapedName}(?=$|[^\\p{L}\\p{N}_])`,
        "iu"
      );
      return folderPattern.test(normalizedQuestion);
    });
}
