
package com.signconnect.controller;

import java.util.List;

import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.security.core.Authentication;
import org.springframework.web.bind.annotation.CrossOrigin;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PatchMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import com.signconnect.dto.ConversationRequest;
import com.signconnect.dto.ConversationResponse;
import com.signconnect.service.ConversationService;

import jakarta.validation.Valid;

@RestController
@RequestMapping("/api/conversations")
@CrossOrigin(origins = "*")
public class ConversationController {

    private final ConversationService conversationService;

    public ConversationController(ConversationService conversationService) {
        this.conversationService = conversationService;
    }

    @PostMapping
    public ResponseEntity<ConversationResponse> createConversation(
            Authentication authentication,
            @Valid @RequestBody ConversationRequest request
    ) {
        ConversationResponse response =
                conversationService.createConversation(
                        authentication.getName(),
                        request
                );

        return ResponseEntity.status(HttpStatus.CREATED).body(response);
    }

    @GetMapping
    public ResponseEntity<List<ConversationResponse>> getUserConversations(
            Authentication authentication
    ) {
        return ResponseEntity.ok(
                conversationService.getUserConversations(
                        authentication.getName()
                )
        );
    }

    @GetMapping("/{id}")
    public ResponseEntity<ConversationResponse> getConversation(
            Authentication authentication,
            @PathVariable Long id
    ) {
        return ResponseEntity.ok(
                conversationService.getConversation(
                        authentication.getName(),
                        id
                )
        );
    }

    @PatchMapping("/{id}/end")
    public ResponseEntity<ConversationResponse> endConversation(
            Authentication authentication,
            @PathVariable Long id
    ) {
        return ResponseEntity.ok(
                conversationService.endConversation(
                        authentication.getName(),
                        id
                )
        );
    }
}
