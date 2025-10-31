package com.example.ragplugin;

import okhttp3.*;
import java.io.IOException;

public class HttpClientExample {
    private final OkHttpClient client = new OkHttpClient();
    private final String baseUrl;

    public HttpClientExample(String baseUrl) { this.baseUrl = baseUrl; }

    public String retrieve(String query) throws IOException {
        String json = "{\"query\": \"" + query.replace("\"", "\\\"") + "\", \"top_k\": 5}";
        RequestBody body = RequestBody.create(json, MediaType.get("application/json"));
        Request request = new Request.Builder().url(baseUrl + "/retrieve").post(body).build();
        try (Response res = client.newCall(request).execute()) {
            if (!res.isSuccessful()) throw new IOException("Unexpected " + res);
            return res.body().string();
        }
    }

    public String generate(String instruction, String[] context) throws IOException {
        StringBuilder ctx = new StringBuilder("[");
        for (int i = 0; i < context.length; i++) {
            ctx.append("\"").append(context[i].replace("\"","\\\"")).append("\"");
            if (i < context.length - 1) ctx.append(",");
        }
        ctx.append("]");
        String json = "{\"instruction\": \"" + instruction.replace("\"","\\\"") + "\", \"context_chunks\": " + ctx.toString() + "}";
        RequestBody body = RequestBody.create(json, MediaType.get("application/json"));
        Request request = new Request.Builder().url(baseUrl + "/generate").post(body).build();
        try (Response res = client.newCall(request).execute()) {
            if (!res.isSuccessful()) throw new IOException("Unexpected " + res);
            return res.body().string();
        }
    }
}