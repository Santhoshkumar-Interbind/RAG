package com.example.ragplugin;

import com.intellij.openapi.actionSystem.AnAction;
import com.intellij.openapi.actionSystem.AnActionEvent;
import com.intellij.openapi.editor.Editor;
import com.intellij.openapi.editor.Document;
import com.intellij.openapi.project.Project;
import com.intellij.openapi.ui.Messages;
import com.intellij.openapi.command.WriteCommandAction;

public class GenerateAction extends AnAction {
    private final HttpClientExample client = new HttpClientExample("http://localhost:8000");

    @Override
    public void actionPerformed(AnActionEvent e) {
        Project project = e.getProject();
        Editor editor = e.getData(com.intellij.openapi.actionSystem.CommonDataKeys.EDITOR);
        if (project == null || editor == null) {
            Messages.showInfoMessage("Open a file in editor first.", "RAG Generate");
            return;
        }
        Document doc = editor.getDocument();
        String selection = editor.getSelectionModel().getSelectedText();
        if (selection == null) selection = doc.getText();

        try {
            String retrieveResp = client.retrieve(selection);
            // For brevity we use selection as fallback context
            String[] contexts = new String[] { selection };

            String instruction = "Refactor this method to improve clarity and add Javadoc.";
            String genResp = client.generate(instruction, contexts);

            String generatedText = genResp;

            int ans = Messages.showYesNoDialog(project, "Apply generated code?\n\n" + generatedText, "RAG Generated", null);
            if (ans == Messages.YES) {
                WriteCommandAction.runWriteCommandAction(project, () -> doc.setText(generatedText));
            }
        } catch (Exception ex) {
            Messages.showErrorDialog(project, "Error: " + ex.getMessage(), "RAG Generate");
        }
    }
}