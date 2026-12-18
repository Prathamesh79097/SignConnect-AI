
package com.signconnect.controller;

import java.util.List;

import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.security.core.Authentication;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import com.signconnect.dto.RecognitionHistoryRequest;
import com.signconnect.dto.RecognitionHistoryResponse;
import com.signconnect.service.RecognitionHistoryService;

import jakarta.validation.Valid;

@RestController
@RequestMapping("/api/recognition-history")
public class RecognitionHistoryController {

    private final RecognitionHistoryService recognitionHistoryService;

    public RecognitionHistoryController(
            RecognitionHistoryService recognitionHistoryService) {

        this.recognitionHistoryService = recognitionHistoryService;
    }

    @PostMapping
    public ResponseEntity<RecognitionHistoryResponse> saveRecognition(
            @Valid @RequestBody RecognitionHistoryRequest request,
            Authentication authentication) {

        RecognitionHistoryResponse response =
                recognitionHistoryService.saveRecognition(
                        authentication.getName(),
                        request
                );

        return ResponseEntity
                .status(HttpStatus.CREATED)
                .body(response);
    }

    @GetMapping
    public ResponseEntity<List<RecognitionHistoryResponse>>
            getMyRecognitionHistory(Authentication authentication) {

        List<RecognitionHistoryResponse> history =
                recognitionHistoryService.getMyRecognitionHistory(
                        authentication.getName()
                );

        return ResponseEntity.ok(history);
    }

    @GetMapping("/{recognitionId}")
    public ResponseEntity<RecognitionHistoryResponse> getRecognitionById(
            @PathVariable Long recognitionId,
            Authentication authentication) {

        RecognitionHistoryResponse response =
                recognitionHistoryService.getRecognitionById(
                        authentication.getName(),
                        recognitionId
                );

        return ResponseEntity.ok(response);
    }

    @GetMapping("/conversation/{conversationId}")
    public ResponseEntity<List<RecognitionHistoryResponse>>
            getConversationHistory(
                    @PathVariable Long conversationId,
                    Authentication authentication) {

        List<RecognitionHistoryResponse> history =
                recognitionHistoryService.getConversationHistory(
                        authentication.getName(),
                        conversationId
                );

        return ResponseEntity.ok(history);
    }
}
