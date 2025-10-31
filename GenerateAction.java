package com.example.ragplugin;

import com.intellij.openapi.actionSystem.AnAction;
import com.intellij.openapi.actionSystem.AnActionEvent;
import com.intellij.openapi.editor.Editor;
import com.intellij.openapi.editor.Document;
import com.intellij.openapi.project.Project;
import com.intellij.openapi.ui.Messages;
import com.intellij.openapi.command.WriteCommandAction;
import okhttp3.*;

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
            // 1) retrieve top chunks
            String retrieveResp = client.retrieve(selection);
            // parse retrieveResp (JSON) and extract texts (left as exercise; you can use org.json or gson)
            // For brevity assume you parsed two context chunks into an array 'contexts'
            String[] contexts = new String[] { selection }; // quick fallback

            // 2) ask generation
            String instruction = "Refactor this method to improve clarity and add Javadoc."; // prompt example
            String genResp = client.generate(instruction, contexts);
            // parse genResp to extract generated text. Here we simply display raw response.
            String generatedText = genResp;

            // 3) show preview and apply on accept
            int ans = Messages.showYesNoDialog(project, "Apply generated code?\n\n" + generatedText, "RAG Generated", null);
            if (ans == Messages.YES) {
                WriteCommandAction.runWriteCommandAction(project, () -> doc.setText(generatedText));
            }
        } catch (Exception ex) {
            Messages.showErrorDialog(project, "Error: " + ex.getMessage(), "RAG Generate");
        }
    }
}